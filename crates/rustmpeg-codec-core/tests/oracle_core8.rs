//! Oracle tests for the libavcodec core/framework ports of wave 327
//! (`PROGRESS.json` entries):
//!
//! * `libavcodec/blockdsp.c` + `libavcodec/blockdsp.h`
//!   ([`rustmpeg_codec_core::blockdsp`])
//! * `libavcodec/bswapdsp.c` + `libavcodec/bswapdsp.h`
//!   ([`rustmpeg_codec_core::bswapdsp`])
//! * `libavcodec/videodsp.c` + `libavcodec/videodsp.h` +
//!   `libavcodec/videodsp_template.c` +
//!   `libavcodec/bit_depth_template.c` (the `emulated_edge_mc` template)
//!   ([`rustmpeg_codec_core::videodsp`])
//!
//! # Oracles
//!
//! The expected transcripts below were produced by gcc-compiled C harnesses
//! that `#include` the verbatim FFmpeg release/9.1 sources of the three
//! modules (with minimal stub headers for the unrelated libavutil types):
//!
//! * `blockdsp`: `libavcodec/blockdsp.c` is compiled as-is. The transcript
//!   prints the function pointers installed by `ff_blockdsp_init()`,
//!   `clear_block_c` / `clear_blocks_c` zeroing and sentinel preservation,
//!   and the FNV-1a digests of `fill_block16_c` / `fill_block8_c` for
//!   `h = 0`, partial and full heights, tight and padded strides, and both
//!   table slots.
//! * `bswapdsp`: `libavcodec/bswapdsp.c` is compiled as-is. The transcript
//!   prints the function pointers installed by `ff_bswapdsp_init()`,
//!   `bswap_buf` / `bswap16_buf` outputs for zero, partial and full lengths
//!   (with sentinel words past the written range), and in-place calls
//!   through the same pointers.
//! * `videodsp`: `libavcodec/videodsp.c` (which includes
//!   `videodsp_template.c` twice, for `BIT_DEPTH` 8 and 16, and
//!   `bit_depth_template.c`) is compiled as-is. The transcript prints the
//!   `emulated_edge_mc` / `prefetch` selection of `ff_videodsp_init()` for
//!   `bpc` in `{-1,0,1,7,8,9,10,12,16,17,32}`, the destination-buffer
//!   FNV-1a digests of `emulated_edge_mc_8` and `emulated_edge_mc_16` over
//!   interior, partial, full and beyond-edge positions on every side and
//!   corner, differing picture/destination strides, blocks bigger than the
//!   picture, odd block sizes, and `w == 0` / `h == 0` early returns, plus
//!   the `prefetch` no-op digest.
//!
//! The system `ffmpeg` CLI (9.1) has no surface exposing these internal
//! block/DSP building blocks (their effects are observable only through
//! full codec implementations, which are outside `rustmpeg-codec-core`), so
//! the C harnesses are the differential oracle.
//!
//! # Skipped PENDING libavcodec core entries
//!
//! * Threading/scheduling: `executor.c`, `threadprogress.c`, `pthread.c`,
//!   `pthread_frame.c`, `pthread_slice.c`, `frame_thread_encoder.c`,
//!   `w32thread.c`.
//! * Hardware acceleration / device interop: `hw_base_encode*.c`, `amf*`,
//!   `d3d11va.c`, `d3d12va_*.c`, `dxva2*.c`, `cuviddec.c`, `vaapi*.c`,
//!   `vdpau*.c`, `vulkan*.c`, `nvenc*.c`, `nvdec*.c`, `qsv*.c`,
//!   `mf_utils.c`, `mfenc.c`, `mmaldec.c`, `rkmpp*.c`, `v4l2_*.c`,
//!   `oh*.c`, `audiotoolbox*.c`, `videotoolbox*.c`, `mediacodec*.c`,
//!   `omx*.c`, `ffjni.c`, `jni.c`, and all architecture-specific SIMD init
//!   files (`aarch64/`, `arm/`, `mips/`, `ppc/`, `riscv/`, `x86/`,
//!   `loongarch/`, `sparc/`, `alpha/`).
//! * `get_buffer.c` - frame-pool / `get_format` / hw-frames integration
//!   (already skipped in `utils.rs` / `oracle_core6.rs`).
//! * `mpegutils.c` - needs `AVCodecContext.draw_horiz_band`, `slice_flags`,
//!   `hwaccel`, `debug` output and `AVMotionVector` side-data export not
//!   present as a standalone codec-core surface.
//! * `avdct.c` - depends on `idctdsp.c` / `fdctdsp.c` / `pixblockdsp.c`;
//!   `idctdsp.c` and `fdctdsp.c` themselves dispatch into unported
//!   `simple_idct` / `jrevdct` / `jfdct` kernels.
//! * `dsd.c`, `timecode_internal.c`, `log2_tab.c`, `file_open.c` and
//!   `float_scalarproduct.c` - one-line include shims of libavutil sources
//!   that are already ported in `rustmpeg-util`.
//! * `cbs.c`, `cbs_*.c`, `bitstreamfilter.c` and `bsfgraph.c` - require the
//!   unported coded-bitstream-syntax family / legacy BSF graph; the local
//!   BSF framework lives in `bsf.rs`.
//! * `hpeldsp.c` / `qpeldsp.c` - large codec-specific half-pel pixel kernels
//!   (shared with the video codec shard).
//! * Codec-specific DSP/decoder implementation files (`aac*`, `ac3*`,
//!   `bgmc.c`, `dct32_*.c`, `h264*`, `hevc*`, `mpegvideo*`, `vp9*`,
//!   ...) belong to the codec shard crates, not the codec-core framework.
//! * `libavcodec/tests/*` are upstream test programs, not library modules.
//! * Other pure-CPU shared DSP init files (`fdctdsp.c`, `idctdsp.c`,
//!   `hpeldsp.c`, `qpeldsp.c`) remain PENDING and are outside this
//!   3-entry batch.

use std::fmt::Write as _;

use rustmpeg_codec_core::blockdsp::{
    BlockDSPContext, OpFillFunc, clear_block_c, clear_blocks_c, ff_blockdsp_init,
    fill_block16_c, fill_block8_c,
};
use rustmpeg_codec_core::bswapdsp::{
    Bswap16BufFn, BswapBufFn, BswapDSPContext, bswap16_buf, bswap16_buf_in_place, bswap_buf,
    bswap_buf_in_place, ff_bswapdsp_init,
};
use rustmpeg_codec_core::videodsp::{
    EmulatedEdgeMcFn, PrefetchFn, VideoDSPContext, emulated_edge_mc_8, emulated_edge_mc_16,
    ff_videodsp_init, just_return,
};

fn fnv_bytes(data: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn fnv_u32(data: &[u32]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &w in data {
        for b in w.to_ne_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(1_099_511_628_211);
        }
    }
    h
}

fn fnv_u16(data: &[u16]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &w in data {
        for b in w.to_ne_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(1_099_511_628_211);
        }
    }
    h
}

// ===========================================================================
// libavcodec/blockdsp.c + blockdsp.h
// ===========================================================================

const BLOCKDSP_ORACLE: &str = r#"init: clr_block=1 clr_blocks=1 fill0=1 fill1=1
clear_block: nz=0 sentinel_changed=0
clear_blocks: nz=0 sentinel_changed=0
fill16 h0: fnv=e21eba7c7314e583 first=aa sentinel=aa
fill16 h4: fnv=7a0a27204ab30ac3 first=31 sentinel=aa
fill16 h8: fnv=404219c90bcb3983 first=32 sentinel=aa
fill16 h3 stride24: fnv=2ea8dc1a89600193 first=33 sentinel=aa
fill16 h8 stride8: fnv=daaa0ed431595d03 first=34 sentinel=aa
fill8 h0: fnv=e21eba7c7314e583 first=aa sentinel=aa
fill8 h4: fnv=1016d00480ba6603 first=36 sentinel=aa
fill8 h8: fnv=2e2d6c7cba7650c3 first=37 sentinel=aa
fill8 h8 stride16: fnv=4e57a798bde21283 first=38 sentinel=aa
fill8 h5 stride12: fnv=86ac4ae04e3009bb first=39 sentinel=aa"#;

fn blockdsp_driver_output() -> String {
    let mut out = String::new();

    let mut c = BlockDSPContext::default();
    ff_blockdsp_init(&mut c);
    let clr_block: fn(&mut [i16]) = clear_block_c;
    let clr_blocks: fn(&mut [i16]) = clear_blocks_c;
    let _ = writeln!(
        out,
        "init: clr_block={} clr_blocks={} fill0={} fill1={}",
        i32::from(std::ptr::fn_addr_eq(c.clear_block, clr_block)),
        i32::from(std::ptr::fn_addr_eq(c.clear_blocks, clr_blocks)),
        i32::from(std::ptr::fn_addr_eq(
            c.fill_block_tab[0],
            fill_block16_c as OpFillFunc
        )),
        i32::from(std::ptr::fn_addr_eq(
            c.fill_block_tab[1],
            fill_block8_c as OpFillFunc
        ))
    );

    {
        let mut b = [0x5555i16; 80];
        (c.clear_block)(&mut b);
        let nz = b[..64].iter().filter(|&&v| v != 0).count();
        let sent = b[64..].iter().filter(|&&v| v != 0x5555).count();
        let _ = writeln!(out, "clear_block: nz={nz} sentinel_changed={sent}");
    }
    {
        let mut b = [0x5555i16; 400];
        (c.clear_blocks)(&mut b);
        let nz = b[..384].iter().filter(|&&v| v != 0).count();
        let sent = b[384..].iter().filter(|&&v| v != 0x5555).count();
        let _ = writeln!(out, "clear_blocks: nz={nz} sentinel_changed={sent}");
    }

    let cases: [(&str, i32, isize, usize); 10] = [
        ("fill16 h0", 0, 16, 0),
        ("fill16 h4", 4, 16, 0),
        ("fill16 h8", 8, 16, 0),
        ("fill16 h3 stride24", 3, 24, 0),
        ("fill16 h8 stride8", 8, 8, 0),
        ("fill8 h0", 0, 8, 1),
        ("fill8 h4", 4, 8, 1),
        ("fill8 h8", 8, 8, 1),
        ("fill8 h8 stride16", 8, 16, 1),
        ("fill8 h5 stride12", 5, 12, 1),
    ];
    for (k, (name, h, stride, which)) in cases.iter().enumerate() {
        let mut buf = [0xAAu8; 8 * 24];
        (c.fill_block_tab[*which])(&mut buf, (0x30 + k) as u8, *stride, *h);
        let _ = writeln!(
            out,
            "{name}: fnv={:016x} first={:02x} sentinel={:02x}",
            fnv_bytes(&buf),
            buf[0],
            buf[buf.len() - 1]
        );
    }

    out
}

#[test]
fn blockdsp_matches_c_oracle() {
    let got = blockdsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), BLOCKDSP_ORACLE);
}

#[test]
fn blockdsp_init_and_edges() {
    let f16: OpFillFunc = fill_block16_c;
    let f8: OpFillFunc = fill_block8_c;
    let clr_block: fn(&mut [i16]) = clear_block_c;
    let clr_blocks: fn(&mut [i16]) = clear_blocks_c;

    let mut c = BlockDSPContext {
        clear_block: |_| {},
        clear_blocks: |_| {},
        fill_block_tab: [fill_block8_c, fill_block16_c],
    };
    ff_blockdsp_init(&mut c);
    assert!(std::ptr::fn_addr_eq(c.clear_block, clr_block));
    assert!(std::ptr::fn_addr_eq(c.clear_blocks, clr_blocks));
    assert!(std::ptr::fn_addr_eq(c.fill_block_tab[0], f16));
    assert!(std::ptr::fn_addr_eq(c.fill_block_tab[1], f8));

    // h <= 0 writes nothing.
    let mut buf = [0x77u8; 32];
    fill_block16_c(&mut buf, 0x11, 16, 0);
    fill_block8_c(&mut buf, 0x22, 8, -3);
    assert_eq!(buf, [0x77u8; 32]);

    // Padding between rows is left untouched.
    let mut buf = [0xAAu8; 4 * 10];
    fill_block8_c(&mut buf, 0x5A, 10, 4);
    for y in 0..4usize {
        for x in 0..10usize {
            let expected = if x < 8 { 0x5A } else { 0xAA };
            assert_eq!(buf[y * 10 + x], expected, "y={y} x={x}");
        }
    }

    // Exact clear sizes: 64 and 384 elements.
    let mut b = [1i16; 65];
    clear_block_c(&mut b);
    assert!(b[..64].iter().all(|&v| v == 0));
    assert_eq!(b[64], 1);
    let mut b = [1i16; 385];
    clear_blocks_c(&mut b);
    assert!(b[..384].iter().all(|&v| v == 0));
    assert_eq!(b[384], 1);
}

#[test]
#[should_panic(expected = "negative line_size")]
fn blockdsp_negative_linesize_is_rejected() {
    let mut buf = [0u8; 64];
    fill_block16_c(&mut buf, 0x55, -16, 2);
}

// ===========================================================================
// libavcodec/bswapdsp.c + bswapdsp.h
// ===========================================================================

const BSWAPDSP_ORACLE: &str = r#"init: bswap_buf=1 bswap16_buf=1
bswap_buf w=0: fnv=01a01d9a4d02a4f3 sentinel=deadbeef
bswap_buf w=5: fnv=b1aa48793af99a45 out0=04030201 out4=48474645 out5=deadbeef
bswap_buf w=16: fnv=cacf29e172e028a6 out15=03030201 out16=deadbeef
bswap16_buf len=0: fnv=a53015219cf7a113 sentinel=beef
bswap16_buf len=7: fnv=4a752ea5a3590e00 out0=3412 out6=5e18 out7=beef
bswap16_buf len=20: fnv=46b5f184805bc8ab out19=b925 out20=beef
bswap_buf inplace: fnv=ab0fab0ca90a9a1b b0=04030201 b16=74533211
bswap16_buf inplace: fnv=c60c08dab13ed657 b0=0180 b20=7d95"#;

fn bswapdsp_driver_output() -> String {
    let mut out = String::new();

    let mut c = BswapDSPContext::default();
    ff_bswapdsp_init(&mut c);
    let sw32: BswapBufFn = bswap_buf;
    let sw16: Bswap16BufFn = bswap16_buf;
    let _ = writeln!(
        out,
        "init: bswap_buf={} bswap16_buf={}",
        i32::from(std::ptr::fn_addr_eq(c.bswap_buf, sw32)),
        i32::from(std::ptr::fn_addr_eq(c.bswap16_buf, sw16))
    );

    {
        let mut src = [0u32; 16];
        for (i, s) in src.iter_mut().enumerate() {
            *s = 0x0102_0304u32.wrapping_add((i as u32).wrapping_mul(0x1111_1111));
        }
        let mut dst = [0xDEAD_BEEFu32; 20];
        (c.bswap_buf)(&mut dst, &src, 0);
        let _ = writeln!(
            out,
            "bswap_buf w=0: fnv={:016x} sentinel={:08x}",
            fnv_u32(&dst),
            dst[0]
        );
        (c.bswap_buf)(&mut dst, &src, 5);
        let _ = writeln!(
            out,
            "bswap_buf w=5: fnv={:016x} out0={:08x} out4={:08x} out5={:08x}",
            fnv_u32(&dst),
            dst[0],
            dst[4],
            dst[5]
        );
        (c.bswap_buf)(&mut dst, &src, 16);
        let _ = writeln!(
            out,
            "bswap_buf w=16: fnv={:016x} out15={:08x} out16={:08x}",
            fnv_u32(&dst),
            dst[15],
            dst[16]
        );
    }
    {
        let mut src = [0u16; 20];
        for (i, s) in src.iter_mut().enumerate() {
            *s = (0x1234u32 + (i as u32) * 0x0107) as u16;
        }
        let mut dst = [0xBEEFu16; 24];
        (c.bswap16_buf)(&mut dst, &src, 0);
        let _ = writeln!(
            out,
            "bswap16_buf len=0: fnv={:016x} sentinel={:04x}",
            fnv_u16(&dst),
            dst[0]
        );
        (c.bswap16_buf)(&mut dst, &src, 7);
        let _ = writeln!(
            out,
            "bswap16_buf len=7: fnv={:016x} out0={:04x} out6={:04x} out7={:04x}",
            fnv_u16(&dst),
            dst[0],
            dst[6],
            dst[7]
        );
        (c.bswap16_buf)(&mut dst, &src, 20);
        let _ = writeln!(
            out,
            "bswap16_buf len=20: fnv={:016x} out19={:04x} out20={:04x}",
            fnv_u16(&dst),
            dst[19],
            dst[20]
        );
    }
    {
        let mut buf = [0u32; 17];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = 0x0102_0304u32.wrapping_add((i as u32).wrapping_mul(0x0103_0507));
        }
        bswap_buf_in_place(&mut buf, 17);
        let _ = writeln!(
            out,
            "bswap_buf inplace: fnv={:016x} b0={:08x} b16={:08x}",
            fnv_u32(&buf),
            buf[0],
            buf[16]
        );
    }
    {
        let mut buf = [0u16; 21];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (0x8001u32 + (i as u32) * 0x0113) as u16;
        }
        bswap16_buf_in_place(&mut buf, 21);
        let _ = writeln!(
            out,
            "bswap16_buf inplace: fnv={:016x} b0={:04x} b20={:04x}",
            fnv_u16(&buf),
            buf[0],
            buf[20]
        );
    }

    out
}

#[test]
fn bswapdsp_matches_c_oracle() {
    let got = bswapdsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), BSWAPDSP_ORACLE);
}

#[test]
fn bswapdsp_direct_and_edges() {
    let mut c = BswapDSPContext {
        bswap_buf: |_, _, _| {},
        bswap16_buf: |_, _, _| {},
    };
    ff_bswapdsp_init(&mut c);
    let sw32: BswapBufFn = bswap_buf;
    let sw16: Bswap16BufFn = bswap16_buf;
    assert!(std::ptr::fn_addr_eq(c.bswap_buf, sw32));
    assert!(std::ptr::fn_addr_eq(c.bswap16_buf, sw16));

    // Byte-order swap is a pure byte reversal of each element.
    let mut d32 = [0u32; 3];
    bswap_buf(&mut d32, &[0x1122_3344, 0xAABB_CCDD, 0], 3);
    assert_eq!(d32, [0x4433_2211, 0xDDCC_BBAA, 0]);

    let mut d16 = [0u16; 3];
    bswap16_buf(&mut d16, &[0x1122, 0xAABB, 0], 3);
    assert_eq!(d16, [0x2211, 0xBBAA, 0]);

    // Zero/negative lengths write nothing.
    let mut d = [0x1234_5678u32; 4];
    bswap_buf(&mut d, &[1, 2, 3, 4], 0);
    bswap_buf(&mut d, &[1, 2, 3, 4], -2);
    assert_eq!(d, [0x1234_5678; 4]);

    // In-place helpers are equivalent to the out-of-place functions.
    let src32 = [0x0102_0304u32, 0x1020_3040, 0xDEAD_BEEF];
    let mut a = src32;
    let mut b = [0u32; 3];
    bswap_buf(&mut b, &src32, 3);
    bswap_buf_in_place(&mut a, 3);
    assert_eq!(a, b);

    let src16 = [0x0102u16, 0x1020, 0xBEEF];
    let mut a = src16;
    let mut b = [0u16; 3];
    bswap16_buf(&mut b, &src16, 3);
    bswap16_buf_in_place(&mut a, 3);
    assert_eq!(a, b);
}

// ===========================================================================
// libavcodec/videodsp.c + videodsp.h + videodsp_template.c
// ===========================================================================

const VIDEODSP_ORACLE: &str = r#"init: prefetch=1
bpc=-1: emu=8 prefetch=1
bpc=0: emu=8 prefetch=1
bpc=1: emu=8 prefetch=1
bpc=7: emu=8 prefetch=1
bpc=8: emu=8 prefetch=1
bpc=9: emu=16 prefetch=1
bpc=10: emu=16 prefetch=1
bpc=12: emu=16 prefetch=1
bpc=16: emu=16 prefetch=1
bpc=17: emu=16 prefetch=1
bpc=32: emu=16 prefetch=1
8 noedge: fnv=e6e8588396bbb163 b0=05 b1=10 last=a5
8 interior: fnv=101de5fe3a338f83 b0=df b1=ea last=a5
8 left_partial: fnv=806956fa9d4384d3 b0=4f b1=4f last=a5
8 left_full: fnv=e7cc0f9abfcf3bf3 b0=4f b1=4f last=a5
8 left_beyond: fnv=e7cc0f9abfcf3bf3 b0=4f b1=4f last=a5
8 right_partial: fnv=297e0dc7918725b3 b0=d3 b1=de last=a5
8 right_full: fnv=10fc68179663e6a3 b0=f4 b1=f4 last=a5
8 right_beyond: fnv=10fc68179663e6a3 b0=f4 b1=f4 last=a5
8 top_partial: fnv=03addc4a60c924cb b0=1b b1=26 last=a5
8 top_full: fnv=22824d74a7731983 b0=1b b1=26 last=a5
8 top_beyond: fnv=22824d74a7731983 b0=1b b1=26 last=a5
8 bottom_partial: fnv=6a20fd710d97e5bb b0=d7 b1=e2 last=a5
8 bottom_full: fnv=9ae3d0ed523e79c3 b0=46 b1=51 last=a5
8 bottom_beyond: fnv=9ae3d0ed523e79c3 b0=46 b1=51 last=a5
8 corner_tl: fnv=57dee709c79ff3a5 b0=05 b1=05 last=a5
8 corner_br: fnv=22ed3292d47b6243 b0=45 b1=50 last=a5
8 corner_out_tl: fnv=69f6120514a61203 b0=05 b1=05 last=a5
8 corner_out_br: fnv=7163ec454e179383 b0=d5 b1=d5 last=a5
8 wide_pic_stride: fnv=59f0bb5664c20e03 b0=05 b1=05 last=a5
8 block_bigger: fnv=cbb2f64cc411f76b b0=74 b1=74 last=a5
8 dst_stride_gt: fnv=5850c2f13c10ab43 b0=95 b1=a0 last=a5
8 odd_block: fnv=1ae8135a60de14bb b0=9f b1=aa last=a5
8 zero_w: fnv=d89bbdc6b6974b03 b0=a5 b1=a5 last=a5
8 zero_h: fnv=d89bbdc6b6974b03 b0=a5 b1=a5 last=a5
16 noedge: fnv=3b8714d51ecea14b b0=01 b1=80 last=a5
16 interior: fnv=25cc9c5b7e92dc3b b0=d4 b1=cb last=a5
16 left_partial: fnv=df8683a38121ac37 b0=69 b1=a4 last=a5
16 left_full: fnv=cf6012c50ad158d3 b0=69 b1=a4 last=a5
16 left_beyond: fnv=cf6012c50ad158d3 b0=69 b1=a4 last=a5
16 right_partial: fnv=55425f1719db8d47 b0=71 b1=ac last=a5
16 right_beyond: fnv=ee69d0c8c8e6eae3 b0=74 b1=af last=a5
16 top_partial: fnv=80d0b0a4f3943633 b0=03 b1=82 last=a5
16 top_beyond: fnv=c91131f6e2ea0683 b0=03 b1=82 last=a5
16 bottom_partial: fnv=adc259af42d44733 b0=a3 b1=13 last=a5
16 bottom_beyond: fnv=b11a9ae528a4bf03 b0=d7 b1=25 last=a5
16 corner_tl: fnv=ff1c0f5fed95453f b0=01 b1=80 last=a5
16 corner_br: fnv=213d9a77986d921f b0=76 b1=08 last=a5
16 block_bigger: fnv=e88a790142feabaf b0=9d b1=b6 last=a5
16 dst_stride_gt: fnv=5eb509a9c3611a7c b0=0b b1=8a last=a5
16 zero_w: fnv=d89bbdc6b6974b03 b0=a5 b1=a5 last=a5
prefetch digest: fnv=a3b7b5573aab0983"#;

fn run8(
    name: &str,
    w: i32,
    h: i32,
    stride: i32,
    bw: i32,
    bh: i32,
    dst_stride: i32,
    sx: i32,
    sy: i32,
) -> String {
    const ROWS: usize = 160;
    const STRIDE: usize = 128;
    let mut base = vec![0xCCu8; ROWS * STRIDE];
    for y in 0..h {
        for x in 0..w {
            base[y as usize * stride as usize + x as usize] =
                ((y * 37 + x * 11 + 5) & 0xFF) as u8;
        }
    }
    let mut dst = [0xA5u8; 16 * 40];
    let mut ctx = VideoDSPContext::default();
    ff_videodsp_init(&mut ctx, 8);
    (ctx.emulated_edge_mc)(
        &mut dst,
        &base,
        dst_stride as isize,
        stride as isize,
        bw,
        bh,
        sx,
        sy,
        w,
        h,
    );
    format!(
        "{name}: fnv={:016x} b0={:02x} b1={:02x} last={:02x}",
        fnv_bytes(&dst),
        dst[0],
        dst[1],
        dst[dst.len() - 1]
    )
}

fn run16(
    name: &str,
    w: i32,
    h: i32,
    stride: i32,
    bw: i32,
    bh: i32,
    dst_stride: i32,
    sx: i32,
    sy: i32,
) -> String {
    const ROWS: usize = 160;
    const STRIDE: usize = 128;
    let mut base = vec![0xCCu8; ROWS * STRIDE];
    for y in 0..h {
        for x in 0..w {
            let v = (y * 0x1234 + x * 0x0101 + 0x8001) as u16;
            let [lo, hi] = v.to_le_bytes();
            base[y as usize * stride as usize + 2 * x as usize] = lo;
            base[y as usize * stride as usize + 2 * x as usize + 1] = hi;
        }
    }
    let mut dst = [0xA5u8; 16 * 40];
    let mut ctx = VideoDSPContext::default();
    ff_videodsp_init(&mut ctx, 16);
    (ctx.emulated_edge_mc)(
        &mut dst,
        &base,
        dst_stride as isize,
        stride as isize,
        bw,
        bh,
        sx,
        sy,
        w,
        h,
    );
    format!(
        "{name}: fnv={:016x} b0={:02x} b1={:02x} last={:02x}",
        fnv_bytes(&dst),
        dst[0],
        dst[1],
        dst[dst.len() - 1]
    )
}

fn videodsp_driver_output() -> String {
    let mut out = String::new();

    let mut ctx = VideoDSPContext::default();
    ff_videodsp_init(&mut ctx, 8);
    let pf: PrefetchFn = just_return;
    let _ = writeln!(
        out,
        "init: prefetch={}",
        i32::from(std::ptr::fn_addr_eq(ctx.prefetch, pf))
    );

    let f8: EmulatedEdgeMcFn = emulated_edge_mc_8;
    let f16: EmulatedEdgeMcFn = emulated_edge_mc_16;
    for bpc in [-1, 0, 1, 7, 8, 9, 10, 12, 16, 17, 32] {
        let mut c = VideoDSPContext::default();
        ff_videodsp_init(&mut c, bpc);
        let emu = if std::ptr::fn_addr_eq(c.emulated_edge_mc, f8) {
            "8"
        } else if std::ptr::fn_addr_eq(c.emulated_edge_mc, f16) {
            "16"
        } else {
            "?"
        };
        let _ = writeln!(
            out,
            "bpc={bpc}: emu={emu} prefetch={}",
            i32::from(std::ptr::fn_addr_eq(c.prefetch, pf))
        );
    }

    let cases8: [(&str, i32, i32, i32, i32, i32, i32, i32, i32); 24] = [
        ("8 noedge", 16, 16, 16, 8, 8, 8, 0, 0),
        ("8 interior", 16, 16, 16, 8, 8, 8, 3, 5),
        ("8 left_partial", 16, 16, 16, 8, 8, 8, -3, 2),
        ("8 left_full", 16, 16, 16, 8, 8, 8, -8, 2),
        ("8 left_beyond", 16, 16, 16, 8, 8, 8, -20, 2),
        ("8 right_partial", 16, 16, 16, 8, 8, 8, 12, 2),
        ("8 right_full", 16, 16, 16, 8, 8, 8, 16, 2),
        ("8 right_beyond", 16, 16, 16, 8, 8, 8, 30, 2),
        ("8 top_partial", 16, 16, 16, 8, 8, 8, 2, -3),
        ("8 top_full", 16, 16, 16, 8, 8, 8, 2, -8),
        ("8 top_beyond", 16, 16, 16, 8, 8, 8, 2, -20),
        ("8 bottom_partial", 16, 16, 16, 8, 8, 8, 2, 12),
        ("8 bottom_full", 16, 16, 16, 8, 8, 8, 2, 16),
        ("8 bottom_beyond", 16, 16, 16, 8, 8, 8, 2, 30),
        ("8 corner_tl", 16, 16, 16, 8, 8, 8, -5, -5),
        ("8 corner_br", 16, 16, 16, 8, 8, 8, 12, 12),
        ("8 corner_out_tl", 16, 16, 16, 8, 8, 8, -20, -20),
        ("8 corner_out_br", 16, 16, 16, 8, 8, 8, 40, 40),
        ("8 wide_pic_stride", 12, 10, 32, 8, 9, 24, -4, -2),
        ("8 block_bigger", 8, 8, 8, 16, 16, 16, -4, 3),
        ("8 dst_stride_gt", 16, 12, 16, 8, 8, 20, 3, 3),
        ("8 odd_block", 16, 16, 16, 7, 5, 11, 14, -1),
        ("8 zero_w", 0, 16, 16, 8, 8, 8, 0, 0),
        ("8 zero_h", 16, 0, 16, 8, 8, 8, 0, 0),
    ];
    for c in cases8 {
        out.push_str(&run8(
            c.0, c.1, c.2, c.3, c.4, c.5, c.6, c.7, c.8,
        ));
        out.push('\n');
    }

    let cases16: [(&str, i32, i32, i32, i32, i32, i32, i32, i32); 16] = [
        ("16 noedge", 12, 10, 32, 8, 8, 20, 0, 0),
        ("16 interior", 12, 10, 32, 8, 8, 20, 3, 4),
        ("16 left_partial", 12, 10, 32, 8, 8, 20, -3, 2),
        ("16 left_full", 12, 10, 32, 8, 8, 20, -8, 2),
        ("16 left_beyond", 12, 10, 32, 8, 8, 20, -20, 2),
        ("16 right_partial", 12, 10, 32, 8, 8, 20, 8, 2),
        ("16 right_beyond", 12, 10, 32, 8, 8, 20, 30, 2),
        ("16 top_partial", 12, 10, 32, 8, 8, 20, 2, -3),
        ("16 top_beyond", 12, 10, 32, 8, 8, 20, 2, -20),
        ("16 bottom_partial", 12, 10, 32, 8, 8, 20, 2, 8),
        ("16 bottom_beyond", 12, 10, 32, 8, 8, 20, 2, 30),
        ("16 corner_tl", 12, 10, 32, 8, 8, 20, -5, -5),
        ("16 corner_br", 12, 10, 32, 8, 8, 20, 9, 7),
        ("16 block_bigger", 6, 6, 16, 12, 12, 28, -4, 3),
        ("16 dst_stride_gt", 12, 10, 32, 5, 7, 16, 10, -2),
        ("16 zero_w", 0, 10, 32, 8, 8, 20, 0, 0),
    ];
    for c in cases16 {
        out.push_str(&run16(
            c.0, c.1, c.2, c.3, c.4, c.5, c.6, c.7, c.8,
        ));
        out.push('\n');
    }

    {
        let b = [0x5Au8; 64];
        (ctx.prefetch)(&b, 16, 4);
        let _ = writeln!(out, "prefetch digest: fnv={:016x}", fnv_bytes(&b));
    }

    out
}

#[test]
fn videodsp_matches_c_oracle() {
    let got = videodsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), VIDEODSP_ORACLE);
}

#[test]
fn videodsp_init_and_direct_functions() {
    let f8: EmulatedEdgeMcFn = emulated_edge_mc_8;
    let f16: EmulatedEdgeMcFn = emulated_edge_mc_16;
    let pf: PrefetchFn = just_return;

    for bpc in [-100, -1, 0, 1, 7, 8] {
        let mut c = VideoDSPContext::default();
        ff_videodsp_init(&mut c, bpc);
        assert!(std::ptr::fn_addr_eq(c.emulated_edge_mc, f8), "bpc={bpc}");
        assert!(std::ptr::fn_addr_eq(c.prefetch, pf));
    }
    for bpc in [9, 10, 12, 16, 32, 100] {
        let mut c = VideoDSPContext::default();
        ff_videodsp_init(&mut c, bpc);
        assert!(std::ptr::fn_addr_eq(c.emulated_edge_mc, f16), "bpc={bpc}");
        assert!(std::ptr::fn_addr_eq(c.prefetch, pf));
    }

    // 8-bit: the picture is 4x3; the block is clamped pixel-by-pixel.
    let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut dst = [0u8; 4 * 5];
    emulated_edge_mc_8(&mut dst, &src, 4, 4, 4, 5, -2, -1, 4, 3);
    let expected = [
        [1u8, 1, 1, 2],
        [1, 1, 1, 2],
        [5, 5, 5, 6],
        [9, 9, 9, 10],
        [9, 9, 9, 10],
    ];
    assert_eq!(&dst[..], expected.concat().as_slice());

    // 16-bit: 2x2 picture of uint16 pixels, stride 4 bytes; block 3x3 at
    // (-1,-1) replicates the top-left pixel.
    let mut src16 = [0u8; 8];
    for (i, v) in [0x1122u16, 0x3344, 0x5566, 0x7788].iter().enumerate() {
        let [lo, hi] = v.to_le_bytes();
        src16[i * 2] = lo;
        src16[i * 2 + 1] = hi;
    }
    let mut dst16 = [0u8; 6 * 3];
    emulated_edge_mc_16(&mut dst16, &src16, 6, 4, 3, 3, -1, -1, 2, 2);
    let expected16 = [
        [0x1122u16, 0x1122, 0x3344],
        [0x1122, 0x1122, 0x3344],
        [0x5566, 0x5566, 0x7788],
    ];
    let flat: Vec<u8> = expected16
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(dst16, flat.as_slice());

    // w == 0 or h == 0 leaves dst untouched.
    let mut dst = [0xABu8; 64];
    emulated_edge_mc_8(&mut dst, &src, 8, 4, 8, 8, 0, 0, 0, 3);
    emulated_edge_mc_8(&mut dst, &src, 8, 4, 8, 8, 0, 0, 4, 0);
    emulated_edge_mc_16(&mut dst, &src16, 8, 4, 8, 8, 0, 0, 0, 2);
    assert_eq!(dst, [0xABu8; 64]);
}

#[test]
#[should_panic(expected = "negative linesize")]
fn videodsp_negative_linesize_is_rejected() {
    let src = [0u8; 64];
    let mut dst = [0u8; 64];
    emulated_edge_mc_8(&mut dst, &src, 8, -8, 8, 8, 0, 0, 8, 8);
}
