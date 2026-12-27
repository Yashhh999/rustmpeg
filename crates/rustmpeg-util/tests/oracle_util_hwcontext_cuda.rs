//! Oracle tests for `rustmpeg_util::hwcontext_cuda` — the release/9.1
//! `libavutil/hwcontext_cuda.c` port.
//!
//! # Oracles
//!
//! * **Embedded hex fixtures** generated from the release/9.1 C source
//!   (`cuda_array_format_for_pix_fmt` switch, the `cuda_frames_get_constraints`
//!   lists) joined with the crate's `pixdesc_data.rs` descriptor flags.
//! * **Real `ffprobe` 9.1** (Gyan full build, `--enable-cuda --enable-vulkan`):
//!   `ffprobe -pix_fmts` prints the 270 pixel formats in enum order, so the
//!   row index is the numeric `AVPixelFormat` id.  The test walks `PATH`,
//!   skips binaries whose `-version` mentions `rustmpeg`, and checks every
//!   row against `av_pix_fmt_from_name` / `av_pix_fmt_flags`.
//! * **Mock CUDA driver**: a `CudaFunctions` implementation records every
//!   entry point; the tests drive the full device-create / frames-init /
//!   get-buffer / transfer flows and compare the recorded calls against the
//!   crate's own `imgutils` geometry (an independent oracle for the plane
//!   loop) plus hand-computed expectations.
//!
//! The fixtures are i32 little-endian values concatenated (see
//! `decode_i32s`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rustmpeg_util::error::{AVERROR_BUG, AVERROR_EXTERNAL};
use rustmpeg_util::frame::{av_frame_alloc, av_frame_get_buffer, AVFrame};
use rustmpeg_util::imgutils::av_image_get_linesize;
use rustmpeg_util::log::{
    av_log_default_callback, av_log_get_level, av_log_set_callback, av_log_set_level, AV_LOG_TRACE,
};
use rustmpeg_util::opt::{av_dict_set, AVDictionary, OptObject};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::{
    av_pix_fmt_flags, av_pix_fmt_from_name, AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_NV12, AV_PIX_FMT_NONE, AV_PIX_FMT_PAL8, AV_PIX_FMT_YUV420P,
};

/// `AV_PIX_FMT_VAAPI` (44) — not exported by `pixfmt` yet.
const AV_PIX_FMT_VAAPI: i32 = 44;

// ---------------------------------------------------------------------------
// Fixtures (hex, i32 LE concatenated)
// ---------------------------------------------------------------------------

/// `(pix_fmt_id, CUarray_format)` pairs for all 270 ids, from the
/// `cuda_array_format_for_pix_fmt` switch (release/9.1, HAVE_FFNVCODEC_CUARRAY).
const FIXTURE_ARRAY_FORMAT: &str = "0000000059000000010000000000000002000000000000000300000000000000040000005b000000050000005d00000006000000000000000700000000000000080000000000000009000000000000000a000000000000000b000000000000000c000000000000000d000000000000000e000000000000000f00000000000000100000000000000011000000000000001200000000000000130000000000000014000000000000001500000000000000160000000000000017000000b0000000180000000000000019000000000000001a000000010000001b000000000000001c000000010000001d000000000000001e000000000000001f0000000000000020000000000000002100000000000000220000000000000023000000000000002400000000000000250000000000000026000000000000002700000000000000280000000000000029000000000000002a000000000000002b000000000000002c000000000000002d000000000000002e000000000000002f000000000000003000000000000000310000005e000000320000000000000033000000000000003400000000000000350000000000000036000000000000003700000000000000380000000000000039000000000000003a000000000000003b000000000000003c000000000000003d000000000000003e0000005a0000003f00000000000000400000005c000000410000000000000042000000000000004300000000000000440000005e000000450000000000000046000000000000004700000000000000480000000000000049000000000000004a000000000000004b000000000000004c000000000000004d000000000000004e000000000000004f0000000000000050000000000000005100000000000000520000000000000053000000000000005400000000000000550000000000000056000000000000005700000000000000580000000000000059000000000000005a000000000000005b000000000000005c000000000000005d000000000000005e000000000000005f000000000000006000000000000000610000000000000062000000000000006300000000000000640000000000000065000000a200000066000000000000006700000000000000680000000000000069000000000000006a000000000000006b000000000000006c000000000000006d000000000000006e000000000000006f0000000000000070000000000000007100000000000000720000000000000073000000000000007400000000000000750000000000000076000000000000007700000001000000780000000000000079000000010000007a000000000000007b000000000000007c000000000000007d000000000000007e000000000000007f0000000000000080000000000000008100000000000000820000000000000083000000000000008400000000000000850000000000000086000000000000008700000000000000880000000000000089000000000000008a000000000000008b000000000000008c000000000000008d000000000000008e000000000000008f0000000000000090000000000000009100000000000000920000000000000093000000000000009400000000000000950000000000000096000000000000009700000000000000980000000000000099000000000000009a000000000000009b000000000000009c000000000000009d000000000000009e000000a10000009f00000000000000a000000000000000a100000000000000a200000000000000a300000000000000a400000000000000a500000000000000a600000000000000a700000000000000a800000000000000a9000000a1000000aa00000000000000ab00000000000000ac00000000000000ad00000000000000ae00000000000000af00000000000000b000000000000000b100000000000000b200000000000000b300000000000000b400000000000000b500000000000000b600000000000000b700000000000000b800000000000000b900000000000000ba00000000000000bb00000000000000bc000000b4000000bd00000000000000be00000000000000bf00000000000000c000000000000000c100000000000000c200000000000000c300000000000000c400000000000000c500000000000000c6000000a4000000c700000000000000c8000000b5000000c900000000000000ca000000a4000000cb00000000000000cc000000b5000000cd00000000000000ce00000000000000cf00000000000000d000000000000000d1000000a1000000d200000000000000d300000000000000d400000000000000d500000000000000d600000000000000d700000000000000d800000000000000d900000000000000da00000000000000db00000000000000dc00000000000000dd00000000000000de000000a4000000df00000000000000e0000000b5000000e100000000000000e200000000000000e300000000000000e400000000000000e500000000000000e600000000000000e700000000000000e800000000000000e900000000000000ea00000000000000eb00000000000000ec00000000000000ed00000000000000ee00000000000000ef00000000000000f000000000000000f100000000000000f200000000000000f300000000000000f400000000000000f500000000000000f600000000000000f700000000000000f800000000000000f900000000000000fa00000000000000fb00000000000000fc00000000000000fd00000000000000fe00000000000000ff00000000000000000100000000000001010000000000000201000000000000030100005e0000000401000000000000050100005e00000006010000000000000701000000000000080100000000000009010000000000000a010000000000000b010000000000000c010000000000000d01000000000000";

/// `valid_hw_formats` for `hwconfig == NULL` / `AV_PIX_FMT_CUDA`.
const FIXTURE_HW_NONE: &str = "750000000b010000ffffffff";
/// `valid_sw_formats` for `hwconfig == NULL`.
const FIXTURE_SW_NONE: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000c0000000d0000000e0000000f000000100000001100000012000000130000001400000015000000160000001700000018000000190000001a0000001b0000001c0000001d0000001e0000001f000000200000002100000022000000230000002400000025000000260000002700000028000000290000002a0000002b0000002d0000002e0000002f0000003000000031000000320000003400000035000000360000003700000038000000390000003a0000003b0000003c0000003d0000003e0000003f000000400000004100000042000000430000004400000045000000460000004700000048000000490000004a0000004b0000004c0000004d0000004e0000004f000000500000005100000052000000530000005400000055000000560000005700000058000000590000005a0000005b0000005c0000005d0000005e0000005f0000006000000061000000630000006400000065000000660000006700000068000000690000006a0000006b0000006c0000006d0000006e0000006f0000007000000071000000760000007700000078000000790000007a0000007b0000007c0000007d0000007e0000007f000000800000008100000082000000830000008400000085000000860000008700000088000000890000008a0000008b0000008c0000008d0000008e0000008f000000900000009100000092000000930000009400000095000000960000009700000098000000990000009a0000009b0000009c0000009e0000009f000000a0000000a1000000a2000000a3000000a5000000a6000000a7000000a8000000a9000000aa000000ac000000ad000000ae000000af000000b0000000b1000000b4000000b5000000b6000000b7000000b8000000b9000000ba000000bb000000bc000000bd000000bf000000c0000000c1000000c2000000c3000000c4000000c5000000c6000000c7000000c8000000c9000000ca000000cb000000cc000000cd000000ce000000cf000000d0000000d1000000d2000000d3000000d4000000d5000000d6000000d7000000d8000000d9000000da000000db000000dc000000dd000000de000000df000000e0000000e1000000e2000000e4000000e5000000e6000000e7000000e8000000e9000000ea000000eb000000ec000000ed000000ee000000ef000000f0000000f1000000f2000000f3000000f4000000f5000000f6000000f7000000f8000000fa000000fb000000fc000000fd000000fe000000ff000000000100000101000002010000030100000401000005010000060100000701000008010000090100000c0100000d010000be000000ffffffff";
/// `valid_hw_formats` for `hwconfig->hw_format == AV_PIX_FMT_CUDA`.
const FIXTURE_HW_CUDA: &str = "75000000ffffffff";
/// `valid_sw_formats` for `hwconfig->hw_format == AV_PIX_FMT_CUDA`.
const FIXTURE_SW_CUDA: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000c0000000d0000000e0000000f000000100000001100000012000000130000001400000015000000160000001700000018000000190000001a0000001b0000001c0000001d0000001e0000001f000000200000002100000022000000230000002400000025000000260000002700000028000000290000002a0000002b0000002d0000002e0000002f0000003000000031000000320000003400000035000000360000003700000038000000390000003a0000003b0000003c0000003d0000003e0000003f000000400000004100000042000000430000004400000045000000460000004700000048000000490000004a0000004b0000004c0000004d0000004e0000004f000000500000005100000052000000530000005400000055000000560000005700000058000000590000005a0000005b0000005c0000005d0000005e0000005f0000006000000061000000630000006400000065000000660000006700000068000000690000006a0000006b0000006c0000006d0000006e0000006f0000007000000071000000760000007700000078000000790000007a0000007b0000007c0000007d0000007e0000007f000000800000008100000082000000830000008400000085000000860000008700000088000000890000008a0000008b0000008c0000008d0000008e0000008f000000900000009100000092000000930000009400000095000000960000009700000098000000990000009a0000009b0000009c0000009e0000009f000000a0000000a1000000a2000000a3000000a5000000a6000000a7000000a8000000a9000000aa000000ac000000ad000000ae000000af000000b0000000b1000000b4000000b5000000b6000000b7000000b8000000b9000000ba000000bb000000bc000000bd000000bf000000c0000000c1000000c2000000c3000000c4000000c5000000c6000000c7000000c8000000c9000000ca000000cb000000cc000000cd000000ce000000cf000000d0000000d1000000d2000000d3000000d4000000d5000000d6000000d7000000d8000000d9000000da000000db000000dc000000dd000000de000000df000000e0000000e1000000e2000000e4000000e5000000e6000000e7000000e8000000e9000000ea000000eb000000ec000000ed000000ee000000ef000000f0000000f1000000f2000000f3000000f4000000f5000000f6000000f7000000f8000000fa000000fb000000fc000000fd000000fe000000ff000000000100000101000002010000030100000401000005010000060100000701000008010000090100000c0100000d010000be000000ffffffff";
/// `valid_hw_formats` for `hwconfig->hw_format == AV_PIX_FMT_CUARRAY`.
const FIXTURE_HW_CUARRAY: &str = "0b010000ffffffff";
/// `valid_sw_formats` for `hwconfig->hw_format == AV_PIX_FMT_CUARRAY`.
const FIXTURE_SW_CUARRAY: &str = "000000000400000005000000170000001a0000001c000000310000003e00000040000000440000006500000077000000790000009e000000a9000000bc000000c6000000c8000000ca000000cc000000d1000000de000000e00000000301000005010000ffffffff";

fn hex_decode(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "hex fixture length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

fn decode_i32s(s: &str) -> Vec<i32> {
    let b = hex_decode(s);
    assert!(b.len() % 4 == 0, "fixture is i32-aligned");
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_pairs(s: &str) -> Vec<(i32, i32)> {
    let v = decode_i32s(s);
    assert!(v.len() % 2 == 0);
    v.chunks_exact(2).map(|c| (c[0], c[1])).collect()
}

// ---------------------------------------------------------------------------
// Log capture (static, like the other oracle tests: AVLogCallback is a fn ptr)
// ---------------------------------------------------------------------------

static LOG_LOCK: Mutex<()> = Mutex::new(());
static CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

fn capture_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    CAPTURE
        .lock()
        .expect("log capture lock")
        .push((level, msg.to_string()));
}

fn capture_logs<F: FnOnce()>(f: F) -> String {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    CAPTURE.lock().expect("log capture lock").clear();
    let level = av_log_get_level();
    av_log_set_level(AV_LOG_TRACE);
    av_log_set_callback(Some(capture_callback));
    f();
    av_log_set_callback(Some(av_log_default_callback));
    av_log_set_level(level);
    let captured = CAPTURE.lock().expect("log capture lock");
    captured
        .iter()
        .map(|(_, msg)| msg.as_str())
        .collect::<Vec<_>>()
        .join("")
}

// ---------------------------------------------------------------------------
// Mock CUDA driver
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Init,
    DeviceGetCount(i32),
    DeviceGet(i32),
    DeviceGetAttribute(i32, i32),
    DeviceGetUuid(rustmpeg_util::hwcontext_cuda::CUuuid, rustmpeg_util::hwcontext_cuda::CUdevice),
    CtxCreate(rustmpeg_util::hwcontext_cuda::CUcontext, u32, rustmpeg_util::hwcontext_cuda::CUdevice),
    CtxDestroy(rustmpeg_util::hwcontext_cuda::CUcontext),
    CtxGetCurrent,
    CtxPushCurrent(rustmpeg_util::hwcontext_cuda::CUcontext),
    CtxPopCurrent(rustmpeg_util::hwcontext_cuda::CUcontext),
    PrimaryCtxRetain(rustmpeg_util::hwcontext_cuda::CUcontext, rustmpeg_util::hwcontext_cuda::CUdevice),
    PrimaryCtxRelease(rustmpeg_util::hwcontext_cuda::CUdevice),
    PrimaryCtxSetFlags(rustmpeg_util::hwcontext_cuda::CUdevice, u32),
    PrimaryCtxGetState(rustmpeg_util::hwcontext_cuda::CUdevice, u32, i32),
    MemAlloc(rustmpeg_util::hwcontext_cuda::CUdeviceptr, usize),
    MemFree(rustmpeg_util::hwcontext_cuda::CUdeviceptr),
    MemHostAlloc(usize, u32),
    MemFreeHost(usize),
    Array3DCreate(rustmpeg_util::hwcontext_cuda::CUarray, rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR),
    ArrayDestroy(rustmpeg_util::hwcontext_cuda::CUarray),
    ArrayGetPlane(rustmpeg_util::hwcontext_cuda::CUarray, rustmpeg_util::hwcontext_cuda::CUarray, u32),
    Array3DGetDescriptor(rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR, rustmpeg_util::hwcontext_cuda::CUarray),
    Memcpy2DAsync(rustmpeg_util::hwcontext_cuda::CUDA_MEMCPY2D, rustmpeg_util::hwcontext_cuda::CUstream),
    StreamSynchronize(rustmpeg_util::hwcontext_cuda::CUstream),
}

/// Number of planes `cuArrayGetPlane` reports for a multi-planar parent
/// array (semi-planar = 2, planar = 3, packed = 1).
fn num_planes(parent: &rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR) -> u32 {
    match parent.format {
        rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV12
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P016
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV16
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P216
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_YUV444_8BIT_SEMIPLANAR
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_YUV444_16BIT_SEMIPLANAR => 2,
        rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_420
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_422
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_444
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_420
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_422
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_444 => 3,
        _ => 1,
    }
}

/// Per-plane descriptor a real driver's `cuArrayGetPlane` returns for a
/// multi-planar parent array (basic format, chroma plane halved height for
/// 4:2:0, NumChannels 1 for luma / 2 for interleaved chroma).
fn plane_descriptor(parent: &rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR, plane_idx: u32) -> rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR {
    let mut d = *parent;
    let is_16bit = matches!(
        parent.format,
        rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P016
            | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P216
            | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_YUV444_16BIT_SEMIPLANAR
            | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_420
            | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_422
            | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_444
    );
    let basic = if is_16bit {
        rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT16
    } else {
        rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT8
    };
    match parent.format {
        // Semi-planar (NV12/P016/NV16/P216/NV24/P4xx): plane 0 = Y (1ch),
        // plane 1 = interleaved UV (2ch).
        rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV12
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P016
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV16
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P216
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_YUV444_8BIT_SEMIPLANAR
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_YUV444_16BIT_SEMIPLANAR => {
            d.format = basic;
            d.num_channels = if plane_idx == 0 { 1 } else { 2 };
            if plane_idx > 0
                && matches!(parent.format, rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV12 | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P016)
            {
                d.height = (d.height + 1) / 2;
            }
        }
        // Planar 4:2:0/4:2:2/4:4:4: every plane 1ch.
        rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_420
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_422
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_444
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_420
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_422
        | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_444 => {
            d.format = basic;
            d.num_channels = 1;
            if plane_idx > 0
                && matches!(
                    parent.format,
                    rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_420 | rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_420
                )
            {
                d.height = (d.height + 1) / 2;
            }
        }
        // Packed / unknown: single plane, 1 channel.
        _ => {
            d.format = basic;
            d.num_channels = 1;
        }
    }
    d
}

/// A recording `CudaFunctions` implementation.  Handles are handed out from a
/// monotonic counter so every allocation is distinguishable.
struct MockCuda {
    calls: Mutex<Vec<Call>>,
    next_handle: AtomicU64,
    tex_alignment: i32,
    device_count: i32,
    device_uuid: [u8; 16],
    uuid_override: Mutex<HashMap<i32, [u8; 16]>>,
    primary_ctx_flags: u32,
    primary_ctx_active: i32,
    /// Plane-count override for `cuArrayGetPlane` (`None` = derive from the
    /// parent array format; `Some(0)` models a packed array).
    array_planes: Option<u32>,
    arrays: Mutex<HashMap<rustmpeg_util::hwcontext_cuda::CUarray, rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR>>,
    fail: Mutex<Vec<&'static str>>,
}

impl MockCuda {
    fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            next_handle: AtomicU64::new(0x1000),
            tex_alignment: 32,
            device_count: 1,
            device_uuid: [0xAB; 16],
            uuid_override: Mutex::new(HashMap::new()),
            primary_ctx_flags: 0,
            primary_ctx_active: 0,
            array_planes: None,
            arrays: Mutex::new(HashMap::new()),
            fail: Mutex::new(Vec::new()),
        }
    }

    fn handle(&self) -> u64 {
        self.next_handle.fetch_add(1, Ordering::SeqCst)
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().expect("mock calls").clone()
    }

    fn clear(&self) {
        self.calls.lock().expect("mock calls").clear();
    }

    fn fail_on(&self, name: &'static str) {
        self.fail.lock().expect("mock fail").push(name);
    }

    fn should_fail(&self, name: &str) -> bool {
        let mut f = self.fail.lock().expect("mock fail");
        if let Some(pos) = f.iter().position(|n| *n == name) {
            f.remove(pos);
            true
        } else {
            false
        }
    }
}

impl rustmpeg_util::hwcontext_cuda::CudaFunctions for MockCuda {
    fn cu_init(&self, _flags: u32) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls.lock().expect("calls").push(Call::Init);
        if self.should_fail("cuInit") {
            rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE
        } else {
            rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
        }
    }
    fn cu_device_get_count(&self, count: &mut i32) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *count = self.device_count;
        self.calls
            .lock()
            .expect("calls")
            .push(Call::DeviceGetCount(*count));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_device_get(&self, device: &mut rustmpeg_util::hwcontext_cuda::CUdevice, ordinal: i32) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *device = ordinal;
        self.calls.lock().expect("calls").push(Call::DeviceGet(ordinal));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_device_get_attribute(
        &self,
        pi: &mut i32,
        attrib: rustmpeg_util::hwcontext_cuda::CUdevice_attribute,
        dev: rustmpeg_util::hwcontext_cuda::CUdevice,
    ) -> rustmpeg_util::hwcontext_cuda::CUresult {
        if attrib == rustmpeg_util::hwcontext_cuda::CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT {
            *pi = self.tex_alignment;
        }
        self.calls
            .lock()
            .expect("calls")
            .push(Call::DeviceGetAttribute(attrib, dev));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_device_get_uuid(&self, uuid: &mut rustmpeg_util::hwcontext_cuda::CUuuid, dev: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
        let bytes = self
            .uuid_override
            .lock()
            .expect("uuid")
            .get(&dev)
            .copied()
            .unwrap_or(self.device_uuid);
        *uuid = rustmpeg_util::hwcontext_cuda::CUuuid { bytes };
        self.calls
            .lock()
            .expect("calls")
            .push(Call::DeviceGetUuid(*uuid, dev));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_ctx_create(&self, pctx: &mut rustmpeg_util::hwcontext_cuda::CUcontext, flags: u32, dev: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *pctx = self.handle() as rustmpeg_util::hwcontext_cuda::CUcontext;
        self.calls
            .lock()
            .expect("calls")
            .push(Call::CtxCreate(*pctx, flags, dev));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_ctx_destroy(&self, ctx: rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls.lock().expect("calls").push(Call::CtxDestroy(ctx));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_ctx_get_current(&self, pctx: &mut rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *pctx = 0x200;
        self.calls.lock().expect("calls").push(Call::CtxGetCurrent);
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_ctx_push_current(&self, ctx: rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::CtxPushCurrent(ctx));
        if self.should_fail("cuCtxPushCurrent") {
            rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE
        } else {
            rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
        }
    }
    fn cu_ctx_pop_current(&self, pctx: &mut rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *pctx = 0x300;
        self.calls
            .lock()
            .expect("calls")
            .push(Call::CtxPopCurrent(*pctx));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_device_primary_ctx_retain(&self, pctx: &mut rustmpeg_util::hwcontext_cuda::CUcontext, dev: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *pctx = 0x400;
        self.calls
            .lock()
            .expect("calls")
            .push(Call::PrimaryCtxRetain(*pctx, dev));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_device_primary_ctx_release(&self, dev: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::PrimaryCtxRelease(dev));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_device_primary_ctx_set_flags(&self, dev: rustmpeg_util::hwcontext_cuda::CUdevice, flags: u32) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::PrimaryCtxSetFlags(dev, flags));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_device_primary_ctx_get_state(
        &self,
        dev: rustmpeg_util::hwcontext_cuda::CUdevice,
        flags: &mut u32,
        active: &mut i32,
    ) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *flags = self.primary_ctx_flags;
        *active = self.primary_ctx_active;
        self.calls
            .lock()
            .expect("calls")
            .push(Call::PrimaryCtxGetState(dev, *flags, *active));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_mem_alloc(&self, dptr: &mut rustmpeg_util::hwcontext_cuda::CUdeviceptr, bytesize: usize) -> rustmpeg_util::hwcontext_cuda::CUresult {
        if self.should_fail("cuMemAlloc") {
            self.calls
                .lock()
                .expect("calls")
                .push(Call::MemAlloc(0, bytesize));
            return rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE;
        }
        *dptr = self.handle();
        self.calls
            .lock()
            .expect("calls")
            .push(Call::MemAlloc(*dptr, bytesize));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_mem_free(&self, dptr: rustmpeg_util::hwcontext_cuda::CUdeviceptr) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls.lock().expect("calls").push(Call::MemFree(dptr));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_mem_host_alloc(
        &self,
        pp: &mut Option<Vec<u8>>,
        bytesize: usize,
        flags: u32,
    ) -> rustmpeg_util::hwcontext_cuda::CUresult {
        *pp = Some(vec![0u8; bytesize]);
        self.calls
            .lock()
            .expect("calls")
            .push(Call::MemHostAlloc(bytesize, flags));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_mem_free_host(&self, p: Vec<u8>) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::MemFreeHost(p.len()));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_array_3d_create(
        &self,
        p_handle: &mut rustmpeg_util::hwcontext_cuda::CUarray,
        desc: &rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR,
    ) -> rustmpeg_util::hwcontext_cuda::CUresult {
        let h = self.handle() as rustmpeg_util::hwcontext_cuda::CUarray;
        *p_handle = h;
        self.arrays
            .lock()
            .expect("arrays")
            .insert(h, *desc);
        self.calls
            .lock()
            .expect("calls")
            .push(Call::Array3DCreate(h, *desc));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_array_destroy(&self, h_array: rustmpeg_util::hwcontext_cuda::CUarray) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::ArrayDestroy(h_array));
        rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
    }
    fn cu_array_get_plane(
        &self,
        p_plane_array: &mut rustmpeg_util::hwcontext_cuda::CUarray,
        h_array: rustmpeg_util::hwcontext_cuda::CUarray,
        plane_idx: u32,
    ) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::ArrayGetPlane(h_array, 0, plane_idx));
        let parent = self
            .arrays
            .lock()
            .expect("arrays")
            .get(&h_array)
            .copied();
        let nplanes = match &self.array_planes {
            Some(n) => *n,
            None => parent.as_ref().map_or(1, num_planes),
        };
        if plane_idx < nplanes {
            let sub = h_array + 1 + plane_idx as rustmpeg_util::hwcontext_cuda::CUarray;
            // Real drivers return per-plane descriptors with a *basic*
            // rustmpeg_util::hwcontext_cuda::CUarray_format (the parent NV12/P016/... format is not valid
            // for a sub-array and rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size would reject it).
            let desc = parent
                .as_ref()
                .map_or(rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR::default(), |p| {
                    plane_descriptor(p, plane_idx)
                });
            self.arrays.lock().expect("arrays").insert(sub, desc);
            *p_plane_array = sub;
            rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
        } else {
            rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE
        }
    }
    fn cu_array_3d_get_descriptor(
        &self,
        desc: &mut rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR,
        h_array: rustmpeg_util::hwcontext_cuda::CUarray,
    ) -> rustmpeg_util::hwcontext_cuda::CUresult {
        let d = self
            .arrays
            .lock()
            .expect("arrays")
            .get(&h_array)
            .copied();
        self.calls
            .lock()
            .expect("calls")
            .push(Call::Array3DGetDescriptor(d.unwrap_or_default(), h_array));
        match d {
            Some(d) => {
                *desc = d;
                rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
            }
            None => rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE,
        }
    }
    fn cu_memcpy_2d_async(&self, p_copy: &rustmpeg_util::hwcontext_cuda::CUDA_MEMCPY2D, h_stream: rustmpeg_util::hwcontext_cuda::CUstream) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::Memcpy2DAsync(*p_copy, h_stream));
        if self.should_fail("cuMemcpy2DAsync") {
            rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE
        } else {
            rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
        }
    }
    fn cu_stream_synchronize(&self, h_stream: rustmpeg_util::hwcontext_cuda::CUstream) -> rustmpeg_util::hwcontext_cuda::CUresult {
        self.calls
            .lock()
            .expect("calls")
            .push(Call::StreamSynchronize(h_stream));
        if self.should_fail("cuStreamSynchronize") {
            rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE
        } else {
            rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS
        }
    }
    fn cu_get_error_name(&self, error: rustmpeg_util::hwcontext_cuda::CUresult) -> Option<&'static str> {
        if error == rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS {
            Some("CUDA_SUCCESS")
        } else {
            Some("CUDA_ERROR_INVALID_VALUE")
        }
    }
    fn cu_get_error_string(&self, error: rustmpeg_util::hwcontext_cuda::CUresult) -> Option<&'static str> {
        if error == rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS {
            Some("success")
        } else {
            Some("mock error")
        }
    }
}

// ---------------------------------------------------------------------------
// Context construction helpers
// ---------------------------------------------------------------------------

fn mock_device(cu: Arc<MockCuda>) -> Arc<rustmpeg_util::hwcontext_cuda::AVHWDeviceContext> {
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext {
        p: rustmpeg_util::hwcontext_cuda::AVCUDADeviceContext {
            cuda_ctx: 0,
            stream: 0,
        },
        internal: Some(rustmpeg_util::hwcontext_cuda::AVCUDADeviceContextInternal {
            cuda_dl: Some(cu),
            is_allocated: 1,
            cuda_device: 0,
            flags: 0,
        }),
    }));
    Arc::new(dev)
}

fn frames_ctx(
    device: &Arc<rustmpeg_util::hwcontext_cuda::AVHWDeviceContext>,
    format: i32,
    sw_format: i32,
    w: i32,
    h: i32,
) -> rustmpeg_util::hwcontext_cuda::AVHWFramesContext {
    let mut ctx = rustmpeg_util::hwcontext_cuda::AVHWFramesContext::default();
    ctx.device_ref = Some(device.clone());
    ctx.device_ctx = Some(device.clone());
    ctx.format = format;
    ctx.sw_format = sw_format;
    ctx.width = w;
    ctx.height = h;
    ctx.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDAFramesContext::default()));
    ctx
}

/// Initialise a CUDA frames context and adopt the internal pool (the
/// `av_hwframe_ctx_init` tail).
fn init_frames(ctx: &mut rustmpeg_util::hwcontext_cuda::AVHWFramesContext) -> i32 {
    let ret = rustmpeg_util::hwcontext_cuda::cuda_frames_init(ctx);
    if ret < 0 {
        return ret;
    }
    rustmpeg_util::hwcontext_cuda::cuda_frames_ctx_adopt_pool(ctx);
    0
}

fn host_frame(sw_format: i32, w: i32, h: i32) -> AVFrame {
    let mut f = av_frame_alloc();
    f.format = sw_format;
    f.width = w;
    f.height = h;
    assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
    // Fill with a deterministic pattern so the bottom-up copy is observable.
    for (i, b) in f
        .buf[0]
        .as_mut()
        .expect("host buf")
        .make_mut()
        .iter_mut()
        .enumerate()
    {
        *b = (i % 251) as u8;
    }
    f
}

/// Flip a software frame to bottom-up (negative linesizes, data_offset moved
/// to the last row).
fn make_bottom_up(f: &mut AVFrame, height: i32) {
    for i in 0..3 {
        let ls = f.linesize[i];
        if ls == 0 {
            continue;
        }
        let hplane = if i == 0 { height } else { (height + 1) / 2 };
        f.data_offset[i] += ls as usize * (hplane - 1) as usize;
        f.linesize[i] = -ls;
    }
}

// ---------------------------------------------------------------------------
// Fixture oracles
// ---------------------------------------------------------------------------

#[test]
fn array_format_mapping_matches_fixture() {
    let pairs = decode_pairs(FIXTURE_ARRAY_FORMAT);
    assert_eq!(pairs.len(), 270, "one (id, format) pair per pixel format");
    for (id, expected) in pairs {
        assert_eq!(
            rustmpeg_util::hwcontext_cuda::cuda_array_format_for_pix_fmt(id),
            expected,
            "cuda_array_format_for_pix_fmt({id})"
        );
    }
    // The mapped set is exactly the C switch (25 formats).
    let mapped: Vec<i32> = decode_pairs(FIXTURE_ARRAY_FORMAT)
        .into_iter()
        .filter(|(_, c)| *c != 0)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(mapped.len(), 25);
}

#[test]
fn array_format_mapping_names() {
    // Cross-check the mapped ids against the crate's name table.
    let names: &[(i32, &str)] = &[
        (0, "yuv420p"),
        (4, "yuv422p"),
        (5, "yuv444p"),
        (23, "nv12"),
        (26, "rgba"),
        (28, "bgra"),
        (49, "yuv444p16le"),
        (62, "yuv420p10le"),
        (64, "yuv422p10le"),
        (68, "yuv444p10le"),
        (101, "nv16"),
        (119, "rgb0"),
        (121, "bgr0"),
        (158, "p010le"),
        (169, "p016le"),
        (188, "nv24"),
        (198, "p210le"),
        (200, "p410le"),
        (202, "p216le"),
        (204, "p416le"),
        (209, "p012le"),
        (222, "p212le"),
        (224, "p412le"),
        (259, "yuv444p10msble"),
        (261, "yuv444p12msble"),
    ];
    for (id, name) in names {
        assert_eq!(av_pix_fmt_from_name(name), Some(*id), "name {name}");
        assert_ne!(
            rustmpeg_util::hwcontext_cuda::cuda_array_format_for_pix_fmt(*id),
            0,
            "mapped {name}"
        );
    }
}

#[test]
fn constraints_match_fixture() {
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);

    let mut c = rustmpeg_util::hwcontext_cuda::AVHWFramesConstraints::default();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_get_constraints(&mut dev, None, &mut c), 0);
    assert_eq!(
        c.valid_hw_formats.as_deref(),
        Some(&decode_i32s(FIXTURE_HW_NONE)[..])
    );
    assert_eq!(
        c.valid_sw_formats.as_deref(),
        Some(&decode_i32s(FIXTURE_SW_NONE)[..])
    );

    let cfg = rustmpeg_util::hwcontext_cuda::AVCUDAHWConfig {
        hw_format: rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA,
    };
    let mut c = rustmpeg_util::hwcontext_cuda::AVHWFramesConstraints::default();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_get_constraints(&mut dev, Some(&cfg), &mut c), 0);
    assert_eq!(
        c.valid_hw_formats.as_deref(),
        Some(&decode_i32s(FIXTURE_HW_CUDA)[..])
    );
    assert_eq!(
        c.valid_sw_formats.as_deref(),
        Some(&decode_i32s(FIXTURE_SW_CUDA)[..])
    );

    let cfg = rustmpeg_util::hwcontext_cuda::AVCUDAHWConfig {
        hw_format: rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY,
    };
    let mut c = rustmpeg_util::hwcontext_cuda::AVHWFramesConstraints::default();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_get_constraints(&mut dev, Some(&cfg), &mut c), 0);
    assert_eq!(
        c.valid_hw_formats.as_deref(),
        Some(&decode_i32s(FIXTURE_HW_CUARRAY)[..])
    );
    assert_eq!(
        c.valid_sw_formats.as_deref(),
        Some(&decode_i32s(FIXTURE_SW_CUARRAY)[..])
    );

    // The sw lists are NONE-terminated and the CUARRAY list is exactly the
    // mapped format set.
    let sw_none = decode_i32s(FIXTURE_SW_NONE);
    assert_eq!(sw_none.last(), Some(&AV_PIX_FMT_NONE));
    let sw_cuarray = decode_i32s(FIXTURE_SW_CUARRAY);
    assert_eq!(sw_cuarray.last(), Some(&AV_PIX_FMT_NONE));
    let mapped: Vec<i32> = decode_pairs(FIXTURE_ARRAY_FORMAT)
        .into_iter()
        .filter(|(_, c)| *c != 0)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(&sw_cuarray[..sw_cuarray.len() - 1], &mapped[..]);
}

#[test]
fn constraints_sw_flags_oracle() {
    // Every format in the NULL/CUDA sw list must be a real descriptor
    // without HWACCEL/PALETTE; the CUARRAY list must be the mapped set.
    let sw_none = decode_i32s(FIXTURE_SW_NONE);
    for id in &sw_none[..sw_none.len() - 1] {
        if *id == rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_VULKAN {
            continue;
        }
        let desc = av_pix_fmt_desc_get(*id).unwrap_or_else(|| panic!("descriptor {id}"));
        assert_eq!(
            desc.flags & (AV_PIX_FMT_FLAG_HWACCEL | 1 << 1),
            0,
            "flags {id}"
        );
    }
    // VULKAN is appended last (before the terminator) for NULL/CUDA.
    assert_eq!(sw_none[sw_none.len() - 2], rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_VULKAN);
}

// ---------------------------------------------------------------------------
// Real ffprobe 9.1 oracle
// ---------------------------------------------------------------------------

fn find_ffprobe() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let p = dir.join(name);
            if p.is_file() {
                if let Ok(out) = std::process::Command::new(&p).arg("-version").output() {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    if !stdout.contains("rustmpeg") && !stderr.contains("rustmpeg") {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

/// `ffprobe -pix_fmts`: the table is printed in `av_pix_fmt_descriptors[]`
/// order, so the row index is the numeric `AVPixelFormat` id.
fn ffprobe_pix_fmts() -> Option<Vec<(i32, String, String)>> {
    let p = find_ffprobe()?;
    let out = std::process::Command::new(p).arg("-pix_fmts").output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    let mut rows = Vec::new();
    let mut started = false;
    for line in s.lines() {
        if line.trim() == "-----" {
            started = true;
            continue;
        }
        if !started {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 5
            && parts[0].len() == 5
            && parts[0]
                .chars()
                .all(|c| matches!(c, '.' | 'I' | 'O' | 'H' | 'P' | 'B'))
        {
            rows.push((rows.len() as i32, parts[1].to_string(), parts[0].to_string()));
        }
    }
    Some(rows)
}

#[test]
fn ffprobe_pix_fmts_oracle() {
    let Some(rows) = ffprobe_pix_fmts() else {
        eprintln!("ffprobe 9.1 not found on PATH; skipping");
        return;
    };
    assert_eq!(rows.len(), 270, "ffprobe prints one row per pixel format");
    for (id, name, flags) in &rows {
        assert_eq!(
            av_pix_fmt_from_name(name),
            Some(*id),
            "ffprobe row {id} ({name}) must equal the crate enum id"
        );
        let hw = flags.contains('H');
        let our_hw = av_pix_fmt_flags(*id) & AV_PIX_FMT_FLAG_HWACCEL != 0;
        assert_eq!(hw, our_hw, "hwaccel flag for {id} ({name})");
    }
    // Every CUARRAY-mapped format must exist in the real binary.
    for (id, cu) in decode_pairs(FIXTURE_ARRAY_FORMAT) {
        if cu != 0 {
            assert!(
                rows.iter().any(|(i, _, _)| i == &id),
                "mapped format {id} missing from ffprobe -pix_fmts"
            );
        }
    }
    // The native-endian aliases used by the C switch resolve to the LE names.
    let by_name: HashMap<&str, i32> = rows
        .iter()
        .map(|(i, n, _)| (n.as_str(), *i))
        .collect();
    let aliases: &[(&str, i32)] = &[
        ("p010le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P010),
        ("p012le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P012),
        ("p016le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P016),
        ("p210le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P210),
        ("p212le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P212),
        ("p216le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P216),
        ("p410le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P410),
        ("p412le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P412),
        ("p416le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_P416),
        ("yuv420p10le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_YUV420P10),
        ("yuv422p10le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_YUV422P10),
        ("yuv444p10le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_YUV444P10),
        ("yuv444p10msble", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_YUV444P10MSB),
        ("yuv444p12msble", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_YUV444P12MSB),
        ("yuv444p16le", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_YUV444P16),
        ("bgr0", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_0RGB32),
        ("rgb0", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_0BGR32),
        ("bgra", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_RGB32),
        ("rgba", rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_BGR32),
    ];
    for (name, id) in aliases {
        assert_eq!(by_name.get(name), Some(id), "alias {name}");
    }
}

// ---------------------------------------------------------------------------
// Device creation
// ---------------------------------------------------------------------------

fn inject_driver(dev: &mut rustmpeg_util::hwcontext_cuda::AVHWDeviceContext, cu: Arc<MockCuda>) {
    device_priv_mut_for_test(dev).internal = Some(rustmpeg_util::hwcontext_cuda::AVCUDADeviceContextInternal {
        cuda_dl: Some(cu),
        is_allocated: 0,
        cuda_device: 0,
        flags: 0,
    });
}

#[test]
fn device_create_plain() {
    let cu = Arc::new(MockCuda::new());
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, Some("0"), None, 0), 0);
    let calls = cu.calls();
    assert_eq!(calls[0], Call::Init);
    assert_eq!(calls[1], Call::DeviceGet(0));
    assert_eq!(
        calls[2],
        Call::CtxCreate(0x1000, rustmpeg_util::hwcontext_cuda::CU_CTX_SCHED_BLOCKING_SYNC, 0)
    );
    assert_eq!(calls[3], Call::CtxPopCurrent(0x300));
    let hwctx = device_priv_for_test(&dev);
    assert_ne!(hwctx.p.cuda_ctx, 0);
    assert_eq!(hwctx.p.stream, 0);
    assert_eq!(hwctx.internal.as_ref().unwrap().is_allocated, 1);
    assert_eq!(hwctx.internal.as_ref().unwrap().flags, 0);
}

#[test]
fn device_create_primary_ctx() {
    let cu = Arc::new(MockCuda::new());
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());

    let mut opts: Option<AVDictionary> = None;
    assert_eq!(
        av_dict_set(&mut opts, Some("primary_ctx"), Some("1"), 0),
        0
    );

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, Some("1"), opts.as_ref(), 0), 0);
    let calls = cu.calls();
    assert_eq!(calls[0], Call::Init);
    assert_eq!(calls[1], Call::DeviceGet(1));
    assert_eq!(calls[2], Call::PrimaryCtxGetState(1, 0, 0));
    assert_eq!(calls[3], Call::PrimaryCtxSetFlags(1, rustmpeg_util::hwcontext_cuda::CU_CTX_SCHED_BLOCKING_SYNC));
    assert_eq!(calls[4], Call::PrimaryCtxRetain(0x400, 1));
    let hwctx = device_priv_for_test(&dev);
    assert_eq!(
        hwctx.internal.as_ref().unwrap().flags,
        rustmpeg_util::hwcontext_cuda::AV_CUDA_USE_PRIMARY_CONTEXT
    );
    assert_eq!(hwctx.p.cuda_ctx, 0x400);
}

#[test]
fn device_create_primary_ctx_already_active_incompatible() {
    let mut mock = MockCuda::new();
    mock.primary_ctx_flags = 1; // CU_CTX_SCHED_SPIN
    mock.primary_ctx_active = 1;
    let cu = Arc::new(mock);
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());
    let mut opts: Option<AVDictionary> = None;
    assert_eq!(
        av_dict_set(&mut opts, Some("primary_ctx"), Some("1"), 0),
        0
    );
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, opts.as_ref(), 0),
        rustmpeg_util::hwcontext_cuda::AVERROR_ENOTSUP
    );
}

#[test]
fn device_create_current_ctx() {
    let cu = Arc::new(MockCuda::new());
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());
    let mut opts: Option<AVDictionary> = None;
    assert_eq!(
        av_dict_set(&mut opts, Some("current_ctx"), Some("1"), 0),
        0
    );
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, opts.as_ref(), 0), 0);
    let calls = cu.calls();
    assert_eq!(calls[2], Call::CtxGetCurrent);
    let hwctx = device_priv_for_test(&dev);
    assert_eq!(
        hwctx.internal.as_ref().unwrap().flags,
        rustmpeg_util::hwcontext_cuda::AV_CUDA_USE_CURRENT_CONTEXT
    );
    assert_eq!(hwctx.p.cuda_ctx, 0x200);
}

#[test]
fn device_create_both_opts_einval() {
    let cu = Arc::new(MockCuda::new());
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());
    let mut opts: Option<AVDictionary> = None;
    assert_eq!(
        av_dict_set(&mut opts, Some("primary_ctx"), Some("1"), 0),
        0
    );
    assert_eq!(
        av_dict_set(&mut opts, Some("current_ctx"), Some("1"), 0),
        0
    );
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, opts.as_ref(), 0),
        rustmpeg_util::hwcontext_cuda::AVERROR_EINVAL
    );
    assert!(cu.calls().is_empty(), "no CUDA call may happen");
}

#[test]
fn device_create_opts_zero_disables_flags() {
    let cu = Arc::new(MockCuda::new());
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());
    let mut opts: Option<AVDictionary> = None;
    assert_eq!(
        av_dict_set(&mut opts, Some("primary_ctx"), Some("0"), 0),
        0
    );
    assert_eq!(
        av_dict_set(&mut opts, Some("current_ctx"), Some("0"), 0),
        0
    );
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, opts.as_ref(), 0), 0);
    let hwctx = device_priv_for_test(&dev);
    assert_eq!(hwctx.internal.as_ref().unwrap().flags, 0);
    // Plain context creation (no primary/current calls).
    assert!(!cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::PrimaryCtxRetain(..) | Call::CtxGetCurrent)));
}

#[test]
fn device_create_cuda_load_fails() {
    // No injected driver: rustmpeg_util::hwcontext_cuda::cuda_device_init must call rustmpeg_util::hwcontext_cuda::cuda_load_functions,
    // which always fails (-1) in this crate (deviation 1).
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, None, 0), -1);
    let hwctx = device_priv_for_test(&dev);
    assert!(hwctx.internal.is_none(), "uninit clears p.internal");
}

#[test]
fn device_create_init_failure_uninits() {
    let mock = MockCuda::new();
    mock.fail_on("cuInit");
    let cu = Arc::new(mock);
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, None, 0), AVERROR_EXTERNAL);
    let hwctx = device_priv_for_test(&dev);
    assert!(hwctx.internal.is_none());
}

#[test]
fn device_derive_vulkan_uuid() {
    let mut mock = MockCuda::new();
    mock.device_count = 2;
    let cu = Arc::new(mock);
    let mut dst = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dst.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dst, cu.clone());

    // Vulkan source device with a typed properties callback.
    const UUID: [u8; 16] = [0x42; 16];
    let mut src = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_VULKAN);
    src.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::AVVulkanDeviceContext {
        inst: 0x10,
        phys_dev: 0x20,
        get_physical_device_properties2: Some(|_phys_dev, props| {
            let idp = props.id_properties.as_mut().expect("pNext");
            idp.device_uuid = UUID;
        }),
    }));

    // Two CUDA devices; device 1 has the matching UUID.
    cu.uuid_override
        .lock()
        .expect("uuid")
        .insert(1, UUID);

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_derive(&mut dst, &mut src, None, 0), 0);
    let hwctx = device_priv_for_test(&dst);
    assert_eq!(hwctx.internal.as_ref().unwrap().cuda_device, 1);
    // cuDeviceGetUuid was called for both devices.
    let calls = cu.calls();
    let uuids: Vec<&Call> = calls
        .iter()
        .filter(|c| matches!(c, Call::DeviceGetUuid(..)))
        .collect();
    assert_eq!(uuids.len(), 2);
}

#[test]
fn device_derive_non_vulkan_enosys() {
    let cu = Arc::new(MockCuda::new());
    let mut dst = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dst.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dst, cu.clone());
    let mut src = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_VAAPI);
    src.hwctx = Some(Box::new(0u8));
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_device_derive(&mut dst, &mut src, None, 0),
        rustmpeg_util::hwcontext_cuda::AVERROR_ENOSYS
    );
}

#[test]
fn device_derive_uuid_not_found_enodev() {
    let cu = Arc::new(MockCuda::new());
    let mut dst = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dst.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dst, cu.clone());
    let mut src = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_VULKAN);
    src.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::AVVulkanDeviceContext {
        inst: 0,
        phys_dev: 0,
        // Leave the UUID all-zero; the mock devices use 0xAB.
        get_physical_device_properties2: Some(|_, props| {
            let _ = props.id_properties.as_mut();
        }),
    }));
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_device_derive(&mut dst, &mut src, None, 0),
        rustmpeg_util::hwcontext_cuda::AVERROR_ENODEV
    );
}

// ---------------------------------------------------------------------------
// Frames init / get_buffer
// ---------------------------------------------------------------------------

#[test]
fn frames_init_yuv420p() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    {
        let priv_ = frames_priv_for_test(&ctx);
        // tex_alignment doubled for YUV420P (32 -> 64)
        assert_eq!(priv_.tex_alignment, 64);
        assert_eq!(priv_.shift_width, 1);
        assert_eq!(priv_.shift_height, 1);
    }
    assert!(ctx.pool.is_some());
    assert!(ctx.pool_internal.is_some());
    // cuDeviceGetAttribute was called with the texture alignment attribute.
    assert!(cu.calls().iter().any(|c| {
        matches!(c, Call::DeviceGetAttribute(rustmpeg_util::hwcontext_cuda::CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT, 0))
    }));
}

#[test]
fn frames_init_yuv420p_odd_alignment() {
    let mut mock = MockCuda::new();
    mock.tex_alignment = 16;
    let cu = Arc::new(mock);
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let priv_ = frames_priv_for_test(&ctx);
    assert_eq!(priv_.tex_alignment, 32); // 16 * 2
}

#[test]
fn frames_init_non_420_keeps_alignment() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_NV12, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let priv_ = frames_priv_for_test(&ctx);
    assert_eq!(priv_.tex_alignment, 32);
    assert_eq!(priv_.shift_width, 1);
    assert_eq!(priv_.shift_height, 1);
}

#[test]
fn frames_init_palette_enosys() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_PAL8, 64, 48);
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_init(&mut ctx), rustmpeg_util::hwcontext_cuda::AVERROR_ENOSYS);
}

#[test]
fn frames_init_invalid_format_einval() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_NONE, 64, 48);
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_init(&mut ctx), rustmpeg_util::hwcontext_cuda::AVERROR_EINVAL);
}

#[test]
fn frames_init_cuarray_surfaces() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    {
        let priv_ = frames_priv_mut_for_test(&mut ctx);
        priv_.p.cuarray_num_surfaces = 3;
    }
    assert_eq!(init_frames(&mut ctx), 0);
    let calls = cu.calls();
    let creates: Vec<rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR> = calls
        .into_iter()
        .filter_map(|c| match c {
            Call::Array3DCreate(_, desc) => Some(desc),
            _ => None,
        })
        .collect();
    assert_eq!(creates.len(), 3, "one cuArray3DCreate per surface");
    for desc in creates {
        assert_eq!(desc.width, 64);
        assert_eq!(desc.height, 48);
        assert_eq!(desc.format, rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV12);
        assert_eq!(desc.num_channels, 3);
        assert_eq!(
            desc.flags,
            rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_SURFACE_LDST | rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_VIDEO_ENCODE_DECODE
        );
        assert_eq!(desc.depth, 0);
    }
    let priv_ = frames_priv_for_test(&ctx);
    assert_eq!(priv_.p.cuarray_surfaces.len(), 3);
    assert_eq!(priv_.cuarray_num_surfaces_used.load(Ordering::SeqCst), 0);
}

#[test]
fn frames_init_cuarray_user_desc() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    {
        let priv_ = frames_priv_mut_for_test(&mut ctx);
        priv_.p.cuarray_desc.width = 128;
        priv_.p.cuarray_desc.height = 96;
        priv_.p.cuarray_desc.num_channels = 4;
        priv_.p.cuarray_desc.format = rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT8;
        priv_.p.cuarray_desc.flags = 0x8; // user flag preserved
    }
    assert_eq!(init_frames(&mut ctx), 0);
    let priv_ = frames_priv_for_test(&ctx);
    assert_eq!(priv_.p.cuarray_desc.width, 128);
    assert_eq!(priv_.p.cuarray_desc.height, 96);
    assert_eq!(priv_.p.cuarray_desc.num_channels, 4);
    assert_eq!(priv_.p.cuarray_desc.format, rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT8);
    assert_eq!(
        priv_.p.cuarray_desc.flags,
        0x8 | rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_SURFACE_LDST | rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_VIDEO_ENCODE_DECODE
    );
}

#[test]
fn frames_init_cuarray_nonzero_depth_einval() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    {
        let priv_ = frames_priv_mut_for_test(&mut ctx);
        priv_.p.cuarray_desc.depth = 2;
    }
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_init(&mut ctx), rustmpeg_util::hwcontext_cuda::AVERROR_EINVAL);
}

#[test]
fn frames_init_cuarray_bad_format_bug() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    // sw_format that maps to no rustmpeg_util::hwcontext_cuda::CUarray format (e.g. gray8) -> AVERROR_BUG.
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_GRAY8, 64, 48);
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_init(&mut ctx), AVERROR_BUG);
}

#[test]
fn frames_init_cuarray_get_plane_unavailable() {
    let mut mock = MockCuda::new();
    mock.array_planes = Some(u32::MAX); // sentinel: plane query reports unavailable
    let cu = Arc::new(mock);
    // The C check is `!cu->cuArrayGetPlane`; the mock models it with
    // cu_array_get_plane_available() == false.
    struct NoPlane(Arc<MockCuda>);
    impl rustmpeg_util::hwcontext_cuda::CudaFunctions for NoPlane {
        fn cu_init(&self, f: u32) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_init(f)
        }
        fn cu_device_get_count(&self, c: &mut i32) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_get_count(c)
        }
        fn cu_device_get(&self, d: &mut rustmpeg_util::hwcontext_cuda::CUdevice, o: i32) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_get(d, o)
        }
        fn cu_device_get_attribute(
            &self,
            p: &mut i32,
            a: rustmpeg_util::hwcontext_cuda::CUdevice_attribute,
            d: rustmpeg_util::hwcontext_cuda::CUdevice,
        ) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_get_attribute(p, a, d)
        }
        fn cu_device_get_uuid(&self, u: &mut rustmpeg_util::hwcontext_cuda::CUuuid, d: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_get_uuid(u, d)
        }
        fn cu_ctx_create(&self, p: &mut rustmpeg_util::hwcontext_cuda::CUcontext, f: u32, d: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_ctx_create(p, f, d)
        }
        fn cu_ctx_destroy(&self, c: rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_ctx_destroy(c)
        }
        fn cu_ctx_get_current(&self, p: &mut rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_ctx_get_current(p)
        }
        fn cu_ctx_push_current(&self, c: rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_ctx_push_current(c)
        }
        fn cu_ctx_pop_current(&self, p: &mut rustmpeg_util::hwcontext_cuda::CUcontext) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_ctx_pop_current(p)
        }
        fn cu_device_primary_ctx_retain(&self, p: &mut rustmpeg_util::hwcontext_cuda::CUcontext, d: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_primary_ctx_retain(p, d)
        }
        fn cu_device_primary_ctx_release(&self, d: rustmpeg_util::hwcontext_cuda::CUdevice) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_primary_ctx_release(d)
        }
        fn cu_device_primary_ctx_set_flags(&self, d: rustmpeg_util::hwcontext_cuda::CUdevice, f: u32) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_primary_ctx_set_flags(d, f)
        }
        fn cu_device_primary_ctx_get_state(
            &self,
            d: rustmpeg_util::hwcontext_cuda::CUdevice,
            f: &mut u32,
            a: &mut i32,
        ) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_device_primary_ctx_get_state(d, f, a)
        }
        fn cu_mem_alloc(&self, p: &mut rustmpeg_util::hwcontext_cuda::CUdeviceptr, b: usize) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_mem_alloc(p, b)
        }
        fn cu_mem_free(&self, p: rustmpeg_util::hwcontext_cuda::CUdeviceptr) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_mem_free(p)
        }
        fn cu_mem_host_alloc(
            &self,
            p: &mut Option<Vec<u8>>,
            b: usize,
            f: u32,
        ) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_mem_host_alloc(p, b, f)
        }
        fn cu_mem_free_host(&self, p: Vec<u8>) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_mem_free_host(p)
        }
        fn cu_array_3d_create(
            &self,
            p: &mut rustmpeg_util::hwcontext_cuda::CUarray,
            d: &rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR,
        ) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_array_3d_create(p, d)
        }
        fn cu_array_destroy(&self, a: rustmpeg_util::hwcontext_cuda::CUarray) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_array_destroy(a)
        }
        fn cu_array_get_plane(
            &self,
            p: &mut rustmpeg_util::hwcontext_cuda::CUarray,
            a: rustmpeg_util::hwcontext_cuda::CUarray,
            i: u32,
        ) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_array_get_plane(p, a, i)
        }
        fn cu_array_3d_get_descriptor(
            &self,
            d: &mut rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_DESCRIPTOR,
            a: rustmpeg_util::hwcontext_cuda::CUarray,
        ) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_array_3d_get_descriptor(d, a)
        }
        fn cu_memcpy_2d_async(&self, c: &rustmpeg_util::hwcontext_cuda::CUDA_MEMCPY2D, s: rustmpeg_util::hwcontext_cuda::CUstream) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_memcpy_2d_async(c, s)
        }
        fn cu_stream_synchronize(&self, s: rustmpeg_util::hwcontext_cuda::CUstream) -> rustmpeg_util::hwcontext_cuda::CUresult {
            self.0.cu_stream_synchronize(s)
        }
        fn cu_get_error_name(&self, e: rustmpeg_util::hwcontext_cuda::CUresult) -> Option<&'static str> {
            self.0.cu_get_error_name(e)
        }
        fn cu_get_error_string(&self, e: rustmpeg_util::hwcontext_cuda::CUresult) -> Option<&'static str> {
            self.0.cu_get_error_string(e)
        }
        fn cu_array_get_plane_available(&self) -> bool {
            false
        }
    }
    let wrapped = Arc::new(NoPlane(cu));
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext {
        p: rustmpeg_util::hwcontext_cuda::AVCUDADeviceContext::default(),
        internal: Some(rustmpeg_util::hwcontext_cuda::AVCUDADeviceContextInternal {
            cuda_dl: Some(wrapped),
            is_allocated: 1,
            cuda_device: 0,
            flags: 0,
        }),
    }));
    let dev = Arc::new(dev);
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frames_init(&mut ctx), rustmpeg_util::hwcontext_cuda::AVERROR_ENOSYS);
}

#[test]
fn frames_uninit_destroys_unadopted_surfaces() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    {
        let priv_ = frames_priv_mut_for_test(&mut ctx);
        priv_.p.cuarray_num_surfaces = 2;
    }
    assert_eq!(init_frames(&mut ctx), 0);
    let surfaces: Vec<rustmpeg_util::hwcontext_cuda::CUarray> = frames_priv_for_test(&ctx).p.cuarray_surfaces.clone();
    assert_eq!(surfaces.len(), 2);

    // Adopt surface 0 through the pool (no Arc needed: rustmpeg_util::hwcontext_cuda::cuda_get_buffer_ref
    // only reads the context).
    let mut frame = av_frame_alloc();
    frame.format = rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY;
    frame.width = 64;
    frame.height = 48;
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_get_buffer_ref(&ctx, &mut frame), 0);
    assert_eq!(
        frames_priv_for_test(&ctx).cuarray_num_surfaces_used.load(Ordering::SeqCst),
        1
    );

    // frames_uninit must destroy only the unadopted surface (index 1).
    cu.clear();
    rustmpeg_util::hwcontext_cuda::cuda_frames_uninit(&mut ctx);
    let destroys: Vec<rustmpeg_util::hwcontext_cuda::CUarray> = cu
        .calls()
        .into_iter()
        .filter_map(|c| match c {
            Call::ArrayDestroy(a) => Some(a),
            _ => None,
        })
        .collect();
    assert_eq!(destroys, vec![surfaces[1]]);

    // Dropping the frame returns the adopted surface's buffer to the pool
    // (C: the pool release callback recycles it; the surface is destroyed
    // when the pool is uninitialised, not when the frame drops).
    cu.clear();
    drop(frame);
    let destroys: Vec<rustmpeg_util::hwcontext_cuda::CUarray> = cu
        .calls()
        .into_iter()
        .filter_map(|c| match c {
            Call::ArrayDestroy(a) => Some(a),
            _ => None,
        })
        .collect();
    assert!(destroys.is_empty(), "pool recycles, no destroy yet");

    // Dropping the frames context uninitialises the pool, which flushes the
    // recycled buffer and destroys the adopted surface (index 0).
    drop(ctx);
    let destroys: Vec<rustmpeg_util::hwcontext_cuda::CUarray> = cu
        .calls()
        .into_iter()
        .filter_map(|c| match c {
            Call::ArrayDestroy(a) => Some(a),
            _ => None,
        })
        .collect();
    assert_eq!(destroys, vec![surfaces[0]]);
}

// ---------------------------------------------------------------------------
// get_buffer
// ---------------------------------------------------------------------------

#[test]
fn get_buffer_cuda() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut frame = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut frame), 0);
    assert_eq!(frame.format, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA);
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    // YUV420P: U/V linesizes halved and swapped.
    assert_eq!(frame.linesize[1], frame.linesize[0] / 2);
    assert_eq!(frame.linesize[2], frame.linesize[0] / 2);
    let (ptr, size) = cu
        .calls()
        .into_iter()
        .find_map(|c| match c {
            Call::MemAlloc(ptr, size) => Some((ptr, size)),
            _ => None,
        })
        .expect("cuMemAlloc");
    assert_eq!(
        size,
        rustmpeg_util::imgutils::av_image_get_buffer_size(AV_PIX_FMT_YUV420P, 64, 48, 64)
            .unwrap() as usize
    );
    // data[0] is the device pointer.
    assert_eq!(frame.data_offset[0], ptr as usize);
    // The pool buffer keeps the allocation alive (deviation 4).
    let owner = frame.opaque.get::<rustmpeg_util::hwcontext_cuda::CudaFrameOwner>().expect("owner");
    assert!(owner.pool_buf.is_some());
    assert!(rustmpeg_util::hwcontext_cuda::cuda_frame_hw_frames_ctx(&frame).is_some());
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_frame_hw_format(&frame), rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA);
}

#[test]
fn get_buffer_cuarray() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    {
        let priv_ = frames_priv_mut_for_test(&mut ctx);
        priv_.p.cuarray_num_surfaces = 2;
    }
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut frame = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut frame), 0);
    assert_eq!(frame.format, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY);
    // data[0] = the surface array handle, data[1] = the surface index.
    let priv_ = frames_priv_for_test(&ctx);
    let expected_array = priv_.p.cuarray_surfaces[0];
    assert_eq!(frame.data_offset[0], expected_array);
    assert_eq!(frame.data_offset[1], 0);
    // linesize[i] = plane Width * plane NumChannels * elem_size:
    // NV12 plane 0 = 64*1*1 (Y), plane 1 = 64*2*1 (UV).
    assert_eq!(frame.linesize[0], 64);
    assert_eq!(frame.linesize[1], 128);
    // The second allocation adopts surface 1.
    let mut frame2 = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut frame2), 0);
    assert_eq!(frame2.data_offset[0], priv_.p.cuarray_surfaces[1]);
    assert_eq!(frame2.data_offset[1], 1);
}

#[test]
fn get_buffer_cuarray_packed_rgb() {
    let mut mock = MockCuda::new();
    mock.array_planes = Some(0); // cuArrayGetPlane always INVALID_VALUE -> packed
    let cu = Arc::new(mock);
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_RGB32, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);
    let mut frame = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut frame), 0);
    // Packed: only plane 0 is filled (linesize[1] == 0).
    assert_eq!(frame.linesize[0], 64 * 4);
    assert_eq!(frame.linesize[1], 0);
}

#[test]
fn get_buffer_pool_exhausted() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    {
        let priv_ = frames_priv_mut_for_test(&mut ctx);
        priv_.p.cuarray_num_surfaces = 1;
    }
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);
    let mut f1 = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut f1), 0);
    let mut f2 = av_frame_alloc();
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut f2),
        rustmpeg_util::hwcontext_cuda::AVERROR_ENOMEM,
        "pool of 1 surface: second get must fail"
    );
}

// ---------------------------------------------------------------------------
// transfer
// ---------------------------------------------------------------------------

fn memcpy_calls(cu: &MockCuda) -> Vec<rustmpeg_util::hwcontext_cuda::CUDA_MEMCPY2D> {
    cu.calls()
        .into_iter()
        .filter_map(|c| match c {
            Call::Memcpy2DAsync(cpy, _) => Some(cpy),
            _ => None,
        })
        .collect()
}

#[test]
fn transfer_host_to_device_yuv420p() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    cu.clear();

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &host), 0);

    let copies = memcpy_calls(&cu);
    assert_eq!(copies.len(), 3, "one cuMemcpy2DAsync per plane");
    for (i, cpy) in copies.iter().enumerate() {
        assert_eq!(cpy.src_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_HOST, "plane {i}");
        assert_eq!(cpy.dst_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_DEVICE, "plane {i}");
        assert_eq!(cpy.src_pitch, host.linesize[i] as usize, "plane {i}");
        assert_eq!(cpy.dst_pitch, df.linesize[i] as usize, "plane {i}");
        assert_eq!(
            cpy.width_in_bytes,
            av_image_get_linesize(AV_PIX_FMT_YUV420P, 64, i).unwrap() as usize,
            "plane {i}"
        );
        let shift = if i == 0 || i == 3 { 0 } else { 1 };
        assert_eq!(
            cpy.height,
            ((48 + (1 << shift) - 1) >> shift) as usize,
            "plane {i}"
        );
        assert_eq!(cpy.src_host, host.data_offset[i], "plane {i}");
        assert_eq!(cpy.dst_device, df.data_offset[i] as u64, "plane {i}");
    }
    // Host->device: the stream is synchronised (host memory may be reused).
    assert!(cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::StreamSynchronize(_))));
    // Context push/pop around the transfer.
    assert!(cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::CtxPushCurrent(_))));
    assert!(cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::CtxPopCurrent(_))));
}

#[test]
fn transfer_device_to_host_yuv420p() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    let mut host = av_frame_alloc();
    host.format = AV_PIX_FMT_YUV420P;
    host.width = 64;
    host.height = 48;
    assert_eq!(av_frame_get_buffer(&mut host, 0), 0);
    cu.clear();

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut host, &df), 0);
    let copies = memcpy_calls(&cu);
    assert_eq!(copies.len(), 3);
    for (i, cpy) in copies.iter().enumerate() {
        assert_eq!(cpy.src_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_DEVICE);
        assert_eq!(cpy.dst_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_HOST);
        assert_eq!(cpy.src_device, df.data_offset[i] as u64);
        assert_eq!(cpy.dst_host, host.data_offset[i]);
    }
}

#[test]
fn transfer_device_to_device_no_sync() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_NV12, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut src = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut src), 0);
    let mut dst = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut dst), 0);
    cu.clear();

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut dst, &src), 0);
    let copies = memcpy_calls(&cu);
    assert_eq!(copies.len(), 2, "NV12 has 2 planes");
    for (i, cpy) in copies.iter().enumerate() {
        assert_eq!(cpy.src_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_DEVICE);
        assert_eq!(cpy.dst_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_DEVICE);
        assert_eq!(cpy.src_device, src.data_offset[i] as u64);
        assert_eq!(cpy.dst_device, dst.data_offset[i] as u64);
    }
    // Device->device: no stream synchronisation.
    assert!(!cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::StreamSynchronize(_))));
}

#[test]
fn transfer_cuarray_planes() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    let mut host = av_frame_alloc();
    host.format = AV_PIX_FMT_NV12;
    host.width = 64;
    host.height = 48;
    assert_eq!(av_frame_get_buffer(&mut host, 0), 0);
    cu.clear();

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut host, &df), 0);
    let copies = memcpy_calls(&cu);
    assert_eq!(copies.len(), 2, "NV12 CUARRAY: 2 planes");
    for (i, cpy) in copies.iter().enumerate() {
        assert_eq!(cpy.src_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_ARRAY, "plane {i}");
        assert_eq!(cpy.dst_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_HOST, "plane {i}");
        // cuArrayGetPlane(array, i) -> array + 1 + i
        assert_eq!(
            cpy.src_array,
            df.data_offset[0] + 1 + i as rustmpeg_util::hwcontext_cuda::CUarray,
            "plane {i}"
        );
        assert_eq!(cpy.dst_host, host.data_offset[i]);
    }
    // cuArrayGetPlane was called once per plane.
    let calls = cu.calls();
    let planes: Vec<&Call> = calls
        .iter()
        .filter(|c| matches!(c, Call::ArrayGetPlane(..)))
        .collect();
    assert_eq!(planes.len(), 2);
}

#[test]
fn transfer_cuarray_packed_breaks_after_plane0() {
    let mut mock = MockCuda::new();
    mock.array_planes = Some(0);
    let cu = Arc::new(mock);
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_RGB32, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    let mut host = av_frame_alloc();
    host.format = rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_RGB32;
    host.width = 64;
    host.height = 48;
    assert_eq!(av_frame_get_buffer(&mut host, 0), 0);
    cu.clear();

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut host, &df), 0);
    let copies = memcpy_calls(&cu);
    assert_eq!(copies.len(), 1, "packed CUARRAY: only plane 0");
    assert_eq!(copies[0].src_array, df.data_offset[0], "whole array is plane 0");
}

#[test]
fn transfer_bottom_up_src() {
    // A bottom-up software source (negative linesizes) is transferred through
    // a top-down copy.
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    make_bottom_up(&mut host, 48);
    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    cu.clear();

    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &host), 0);
    let copies = memcpy_calls(&cu);
    assert_eq!(copies.len(), 3);
    for (i, cpy) in copies.iter().enumerate() {
        // The source is the top-down copy: positive pitch, host memory.
        assert_eq!(cpy.src_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_HOST);
        assert!(cpy.src_pitch > 0, "plane {i}");
        assert_eq!(
            cpy.src_pitch,
            host.linesize[i].unsigned_abs() as usize,
            "plane {i}"
        );
    }
    // The top-down copy is a transfer buffer (page-locked host memory).
    assert!(cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::MemHostAlloc(..))));
}

#[test]
fn transfer_bottom_up_dst() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    let mut host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    make_bottom_up(&mut host, 48);
    cu.clear();

    // device -> bottom-up software
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut host, &df), 0);
    let copies = memcpy_calls(&cu);
    assert_eq!(copies.len(), 3);
    for cpy in copies.iter() {
        assert_eq!(cpy.dst_memory_type, rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_HOST);
        assert!(cpy.dst_pitch > 0);
    }
}

#[test]
fn transfer_memcpy_failure_syncs_queued() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    cu.clear();
    cu.fail_on("cuMemcpy2DAsync");

    // The first plane's memcpy fails before anything is queued -> no sync.
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &host),
        AVERROR_EXTERNAL
    );
    assert!(!cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::StreamSynchronize(_))));
}

#[test]
fn transfer_sync_failure_returns_external() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    cu.clear();
    cu.fail_on("cuStreamSynchronize");

    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &host),
        AVERROR_EXTERNAL
    );
}

#[test]
fn transfer_ctx_push_failure() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    cu.clear();
    cu.fail_on("cuCtxPushCurrent");

    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &host),
        AVERROR_EXTERNAL
    );
    // The pop is skipped when the push fails.
    assert!(!cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::CtxPopCurrent(_))));
}

#[test]
fn transfer_get_formats() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let mut formats = None;
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_transfer_get_formats(
            &mut ctx,
            rustmpeg_util::hwcontext_cuda::AV_HWFRAME_TRANSFER_DIRECTION_FROM,
            &mut formats
        ),
        0
    );
    assert_eq!(formats, Some(vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE]));
}

#[test]
fn transfer_enosys_for_foreign_hw_format() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    // A frame whose hw_frames_ctx reports a non-CUDA format.
    let mut other = frames_ctx(&dev, AV_PIX_FMT_VAAPI, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut other), 0);
    let other = Arc::new(other);
    let mut foreign = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&other, &mut foreign), 0);

    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    let host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);

    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &foreign),
        rustmpeg_util::hwcontext_cuda::AVERROR_ENOSYS
    );
    assert_eq!(
        rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut foreign, &host),
        rustmpeg_util::hwcontext_cuda::AVERROR_ENOSYS
    );
}

// ---------------------------------------------------------------------------
// Log oracle (exact C message text)
// ---------------------------------------------------------------------------

#[test]
fn log_messages_oracle() {
    // The CHECK_CU failure path logs the exact C expression text.
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);
    let host = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    cu.clear();
    cu.fail_on("cuMemcpy2DAsync");

    let joined = capture_logs(|| {
        let _ = rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &host);
    });
    assert!(
        joined.contains("cu->cuMemcpy2DAsync(&cpy, hwctx->stream) failed"),
        "log: {joined}"
    );
    assert!(
        joined.contains(" -> CUDA_ERROR_INVALID_VALUE: mock error"),
        "log: {joined}"
    );
    // The trace line precedes the failure.
    assert!(joined.contains("Calling cu->cuMemcpy2DAsync(&cpy, hwctx->stream)\n"));
}

#[test]
fn log_messages_cuda_load() {
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    let joined = capture_logs(|| {
        let _ = rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, None, 0);
    });
    assert!(
        joined.contains("Cannot load nvcuda.dll\n"),
        "log: {joined}"
    );
    assert!(
        joined.contains("Could not dynamically load CUDA\n"),
        "log: {joined}"
    );
}

#[test]
fn log_messages_flags_from_opts() {
    let cu = Arc::new(MockCuda::new());
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());
    let mut opts: Option<AVDictionary> = None;
    assert_eq!(
        av_dict_set(&mut opts, Some("primary_ctx"), Some("1"), 0),
        0
    );
    assert_eq!(
        av_dict_set(&mut opts, Some("current_ctx"), Some("1"), 0),
        0
    );
    let joined = capture_logs(|| {
        let _ = rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, None, opts.as_ref(), 0);
    });
    assert!(
        joined.contains("Requested both primary and current CUDA context simultaneously.\n"),
        "log: {joined}"
    );
}

#[test]
fn log_messages_frames_init() {
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_PAL8, 64, 48);
    let joined = capture_logs(|| {
        let _ = rustmpeg_util::hwcontext_cuda::cuda_frames_init(&mut ctx);
    });
    assert!(joined.contains("Palette formats are not supported\n"), "log: {joined}");

    let mut ctx2 = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_NONE, 64, 48);
    let joined = capture_logs(|| {
        let _ = rustmpeg_util::hwcontext_cuda::cuda_frames_init(&mut ctx2);
    });
    assert!(joined.contains("Invalid pixel format\n"), "log: {joined}");
}

// ---------------------------------------------------------------------------
// Misc
// ---------------------------------------------------------------------------

#[test]
fn elem_size_all_formats() {
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT8), 1);
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_SIGNED_INT8), 1);
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT16), 2);
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_SIGNED_INT16), 2);
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_HALF), 2);
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT32), 4);
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_SIGNED_INT32), 4);
    assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_FLOAT), 4);
    for other in [rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV12, rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P016, 0, -1, 0x7fffffff] {
        assert_eq!(rustmpeg_util::hwcontext_cuda::ff_cuda_cuarray_elem_size(other), 0);
    }
}

#[test]
fn descriptor_and_constants() {
    let t = &rustmpeg_util::hwcontext_cuda::FF_HWCONTEXT_TYPE_CUDA;
    assert_eq!(t.type_, rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    assert_eq!(t.name, "CUDA");
    assert_eq!(
        t.pix_fmts,
        &[rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NONE]
    );
    assert_eq!(t.device_hwctx_size, core::mem::size_of::<rustmpeg_util::hwcontext_cuda::CUDADeviceContext>());
    assert_eq!(t.device_hwconfig_size, core::mem::size_of::<rustmpeg_util::hwcontext_cuda::AVCUDAHWConfig>());
    assert_eq!(t.frames_hwctx_size, core::mem::size_of::<rustmpeg_util::hwcontext_cuda::CUDAFramesContext>());

    // The CUDA driver constants are the nv-codec-headers values.
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV12, 0xb0);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P016, 0xa1);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_NV16, 0xa2);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_P216, 0xa4);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_YUV444_8BIT_SEMIPLANAR, 0xb4);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_YUV444_16BIT_SEMIPLANAR, 0xb5);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_420, 0x59);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_420, 0x5a);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_422, 0x5b);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_422, 0x5c);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT8_PLANAR_444, 0x5d);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UINT16_PLANAR_444, 0x5e);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_AD_FORMAT_UNSIGNED_INT8, 0x01);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_SURFACE_LDST, 0x02);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CUDA_ARRAY3D_VIDEO_ENCODE_DECODE, 0x100);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_CTX_SCHED_BLOCKING_SYNC, 4);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT, 14);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_HOST, 1);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_DEVICE, 2);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CU_MEMORYTYPE_ARRAY, 3);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CUDA_SUCCESS, 0);
    assert_eq!(rustmpeg_util::hwcontext_cuda::CUDA_ERROR_INVALID_VALUE, 1);
}

#[test]
fn descriptor_roundtrip_and_serde() {
    let v = {
        // encode/decode are private; round-trip through the pool buffer path.
        let cu = Arc::new(MockCuda::new());
        let dev = mock_device(cu.clone());
        let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NV12, 64, 48);
        {
            let priv_ = frames_priv_mut_for_test(&mut ctx);
            priv_.p.cuarray_num_surfaces = 1;
        }
        assert_eq!(init_frames(&mut ctx), 0);
        let ctx = Arc::new(ctx);
        let mut f = av_frame_alloc();
        assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut f), 0);
        let owner = f.opaque.get::<rustmpeg_util::hwcontext_cuda::CudaFrameOwner>().expect("owner");
        let buf = owner.pool_buf.as_ref().expect("pool buf");
        buf.data().to_vec()
    };
    assert_eq!(v.len(), 16);
    let array = usize::from_ne_bytes(v[..8].try_into().unwrap());
    let index = isize::from_ne_bytes(v[8..].try_into().unwrap());
    // The first pool allocation adopts surface index 0.
    assert_eq!(index, 0);
    assert_ne!(array, 0);
}

#[test]
fn strtol_cases() {
    // The private strtol is exercised through rustmpeg_util::hwcontext_cuda::cuda_device_create's device
    // string (base 0) and rustmpeg_util::hwcontext_cuda::cuda_flags_from_opts (base 10).
    let cu = Arc::new(MockCuda::new());
    let mut dev = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev, cu.clone());
    // device string "0x1" -> base 0 -> 1
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev, Some("0x1"), None, 0), 0);
    let hwctx = device_priv_for_test(&dev);
    assert_eq!(hwctx.internal.as_ref().unwrap().cuda_device, 1);
    // device string " 2 " -> 2
    let mut dev2 = rustmpeg_util::hwcontext_cuda::AVHWDeviceContext::new(rustmpeg_util::hwcontext_cuda::AV_HWDEVICE_TYPE_CUDA);
    dev2.hwctx = Some(Box::new(rustmpeg_util::hwcontext_cuda::CUDADeviceContext::default()));
    inject_driver(&mut dev2, cu.clone());
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_device_create(&mut dev2, Some(" 2 "), None, 0), 0);
    assert_eq!(
        device_priv_for_test(&dev2).internal.as_ref().unwrap().cuda_device,
        2
    );
}

#[test]
fn transfer_pool_recreation() {
    // The transfer pool is recreated when the size changes (C
    // transfer_buffer_alloc).  Drive it through the bottom-up path.
    let cu = Arc::new(MockCuda::new());
    let dev = mock_device(cu.clone());
    let mut ctx = frames_ctx(&dev, rustmpeg_util::hwcontext_cuda::AV_PIX_FMT_CUDA, AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(init_frames(&mut ctx), 0);
    let ctx = Arc::new(ctx);

    let mut df = av_frame_alloc();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_hwframe_get_buffer(&ctx, &mut df), 0);
    let mut bu = host_frame(AV_PIX_FMT_YUV420P, 64, 48);
    make_bottom_up(&mut bu, 48);
    cu.clear();
    assert_eq!(rustmpeg_util::hwcontext_cuda::cuda_transfer_data_ref(&ctx, &mut df, &bu), 0);
    // The transfer buffer was allocated through cuMemHostAlloc.
    assert!(cu
        .calls()
        .iter()
        .any(|c| matches!(c, Call::MemHostAlloc(..))));
}

// ---------------------------------------------------------------------------
// Test-only accessors (the private downcast helpers are not public).
// ---------------------------------------------------------------------------

fn device_priv_for_test(dev: &rustmpeg_util::hwcontext_cuda::AVHWDeviceContext) -> &rustmpeg_util::hwcontext_cuda::CUDADeviceContext {
    dev.hwctx
        .as_ref()
        .expect("hwctx")
        .downcast_ref::<rustmpeg_util::hwcontext_cuda::CUDADeviceContext>()
        .expect("CUDADeviceContext")
}

fn device_priv_mut_for_test(dev: &mut rustmpeg_util::hwcontext_cuda::AVHWDeviceContext) -> &mut rustmpeg_util::hwcontext_cuda::CUDADeviceContext {
    dev.hwctx
        .as_mut()
        .expect("hwctx")
        .downcast_mut::<rustmpeg_util::hwcontext_cuda::CUDADeviceContext>()
        .expect("CUDADeviceContext")
}

fn frames_priv_for_test(ctx: &rustmpeg_util::hwcontext_cuda::AVHWFramesContext) -> &rustmpeg_util::hwcontext_cuda::CUDAFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("hwctx")
        .downcast_ref::<rustmpeg_util::hwcontext_cuda::CUDAFramesContext>()
        .expect("CUDAFramesContext")
}

fn frames_priv_mut_for_test(ctx: &mut rustmpeg_util::hwcontext_cuda::AVHWFramesContext) -> &mut rustmpeg_util::hwcontext_cuda::CUDAFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("hwctx")
        .downcast_mut::<rustmpeg_util::hwcontext_cuda::CUDAFramesContext>()
        .expect("CUDAFramesContext")
}
