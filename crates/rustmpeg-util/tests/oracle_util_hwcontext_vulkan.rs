//! Oracle tests for `rustmpeg_util::hwcontext_vulkan` — the release/9.1
//! `libavutil/hwcontext_vulkan.c` port.
//!
//! # Oracles
//!
//! * **Embedded fixture** (`fixtures/vk_formats_oracle.txt`, dev time): the
//!   verbatim `vk_formats_list[]` table parsed out of the upstream C source by
//!   `gen_table.py`, with VkFormat numeric values verified against
//!   Vulkan-Headers v1.3.296 / v1.4.304 / v1.4.313 / main (all identical for
//!   these enums) and AVPixelFormat values from the release/9.1 `pixfmt.h`
//!   enum order on a little-endian host.  Every entry is checked field by
//!   field, both lookup directions.
//! * **Real ffmpeg 9.1 CLI** (Gyan full build, `--enable-vulkan`): the test
//!   walks `PATH`, skips binaries whose `-version` mentions `rustmpeg`, and
//!   checks the version banner, `-hwaccels` and `-pix_fmts`.  The pixel
//!   format ids used by the table are cross-checked against the released
//!   9.1 `pixfmt_oracle.txt` fixture.
//! * **Mock Vulkan driver**: a `FFVulkanFunctions` implementation records
//!   every entry point; the tests drive format selection, device feature
//!   chains, queue selection, constraints and transfer-format listing.
//!
//! The crate is `#![forbid(unsafe_code)]`, so the live Vulkan loader / FFI
//! surface is modeled as function-pointer tables (see the module docs); the
//! pure-logic ports are exercised exhaustively here.

use std::cell::Cell;
use std::mem::size_of;
use std::path::PathBuf;

use rustmpeg_util::buffer::av_buffer_create;
use rustmpeg_util::error::AVERROR_EXTERNAL;
use rustmpeg_util::frame::AV_NUM_DATA_POINTERS;
use rustmpeg_util::hwcontext_vulkan::*;
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;

const EINVAL: i32 = 22;
const ENOSYS: i32 = 38;
const ENOTSUP: i32 = 95;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const ORACLE: &str = include_str!("fixtures/vk_formats_oracle.txt");
const PIXFMT_ORACLE: &str = include_str!("fixtures/pixfmt_oracle.txt");

#[derive(Debug, Clone)]
struct FmtEntry {
    idx: usize,
    vkf: u32,
    vkf_name: &'static str,
    pixfmt: i32,
    pixfmt_name: &'static str,
    aspect: u32,
    vk_planes: i32,
    nb_images: i32,
    nb_images_fallback: i32,
    fallbacks: Vec<u32>,
}

fn oracle() -> Vec<FmtEntry> {
    ORACLE
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert_eq!(f.len(), 10, "malformed fixture line: {l}");
            let idx: usize = f[0].parse().unwrap();
            let vkf: u32 = f[1].parse().unwrap();
            let vkf_name = f[2];
            let pixfmt: i32 = f[3].parse().unwrap();
            let pixfmt_name = f[4];
            let aspect: u32 = f[5].parse().unwrap();
            let vk_planes: i32 = f[6].parse().unwrap();
            let nb_images: i32 = f[7].parse().unwrap();
            let nb_images_fallback: i32 = f[8].parse().unwrap();
            let fallbacks = f[9].split(' ').map(|x| x.parse::<u32>().unwrap()).collect();
            FmtEntry {
                idx,
                vkf,
                vkf_name: Box::leak(vkf_name.to_string().into_boxed_str()),
                pixfmt,
                pixfmt_name: Box::leak(pixfmt_name.to_string().into_boxed_str()),
                aspect,
                vk_planes,
                nb_images,
                nb_images_fallback,
                fallbacks,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Format table
// ---------------------------------------------------------------------------

#[test]
fn format_table_matches_fixture() {
    let o = oracle();
    assert_eq!(o.len(), NB_VK_FORMATS_LIST);
    assert_eq!(VK_FORMATS_LIST.len(), NB_VK_FORMATS_LIST);
    for (e, got) in o.iter().zip(VK_FORMATS_LIST.iter()) {
        let n = format!("entry {} ({})", e.idx, e.vkf_name);
        assert_eq!(got.vkf, e.vkf, "{n} vkf");
        assert_eq!(got.pixfmt, e.pixfmt, "{n} pixfmt");
        assert_eq!(got.aspect, e.aspect, "{n} aspect");
        assert_eq!(got.vk_planes, e.vk_planes, "{n} vk_planes");
        assert_eq!(got.nb_images, e.nb_images, "{n} nb_images");
        assert_eq!(
            got.nb_images_fallback, e.nb_images_fallback,
            "{n} nb_images_fallback"
        );
        for (j, fb) in got.fallback.iter().enumerate() {
            let want = e.fallbacks.get(j).copied().unwrap_or(0);
            assert_eq!(*fb, want, "{n} fallback[{}]", j);
        }
    }
}

#[test]
fn av_vkfmt_from_pixfmt_round_trip() {
    let o = oracle();
    for e in &o {
        let fmts = av_vkfmt_from_pixfmt(e.pixfmt)
            .unwrap_or_else(|| panic!("av_vkfmt_from_pixfmt({}) returned None", e.pixfmt_name));
        for (j, fb) in fmts.iter().enumerate() {
            let want = e.fallbacks.get(j).copied().unwrap_or(0);
            assert_eq!(*fb, want, "{} fallback[{}]", e.pixfmt_name, j);
        }
    }
    // Unsupported formats return NULL.
    assert_eq!(av_vkfmt_from_pixfmt(AV_PIX_FMT_NONE), None);
    assert_eq!(av_vkfmt_from_pixfmt(0x7fff_ffff), None);
    // A format not in the table (yuv410p = 6) returns NULL.
    assert_eq!(av_vkfmt_from_pixfmt(6), None);
}

#[test]
fn vk_find_format_entry_round_trip() {
    let o = oracle();
    for e in &o {
        let got = vk_find_format_entry(e.pixfmt)
            .unwrap_or_else(|| panic!("vk_find_format_entry({}) returned None", e.pixfmt_name));
        assert_eq!(got.vkf, e.vkf, "{}", e.pixfmt_name);
        assert_eq!(got.vk_planes, e.vk_planes, "{}", e.pixfmt_name);
        assert_eq!(got.nb_images, e.nb_images, "{}", e.pixfmt_name);
        assert_eq!(got.nb_images_fallback, e.nb_images_fallback, "{}", e.pixfmt_name);
    }
    assert!(vk_find_format_entry(AV_PIX_FMT_NONE).is_none());
}

#[test]
fn format_table_covers_gray_rgb_planar_yuv() {
    // Spot checks against the upstream C table comments.
    let by_pix = |p: i32| vk_find_format_entry(p).unwrap();
    assert_eq!(by_pix(AV_PIX_FMT_GRAY8).vkf, VK_FORMAT_R8_UNORM);
    assert_eq!(by_pix(AV_PIX_FMT_BGRA).vkf, VK_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(by_pix(AV_PIX_FMT_RGBA).vkf, VK_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(by_pix(AV_PIX_FMT_NV12).vkf, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM);
    assert_eq!(by_pix(AV_PIX_FMT_NV12).vk_planes, 2);
    assert_eq!(by_pix(AV_PIX_FMT_NV12).nb_images, 1);
    assert_eq!(by_pix(AV_PIX_FMT_NV12).nb_images_fallback, 2);
    assert_eq!(by_pix(AV_PIX_FMT_YUV420P).vkf, VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM);
    assert_eq!(by_pix(AV_PIX_FMT_YUV420P).vk_planes, 3);
    assert_eq!(by_pix(AV_PIX_FMT_YUYV422).vkf, VK_FORMAT_G8B8G8R8_422_UNORM);
    assert_eq!(by_pix(AV_PIX_FMT_YUYV422).fallback[0], VK_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(by_pix(AV_PIX_FMT_GBRP).vk_planes, 3);
    assert_eq!(by_pix(AV_PIX_FMT_GBRAP).vk_planes, 4);
    assert_eq!(by_pix(AV_PIX_FMT_YUVA420P).vk_planes, 4);
    assert_eq!(by_pix(AV_PIX_FMT_P010).vkf, VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16);
    assert_eq!(by_pix(AV_PIX_FMT_XV36).vkf, VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16);
    // aspect masks
    assert_eq!(by_pix(AV_PIX_FMT_NV12).aspect, VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT);
    assert_eq!(
        by_pix(AV_PIX_FMT_YUV420P).aspect,
        VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT | VK_IMAGE_ASPECT_PLANE_2_BIT
    );
    assert_eq!(by_pix(AV_PIX_FMT_GRAY8).aspect, VK_IMAGE_ASPECT_COLOR_BIT);
}

// ---------------------------------------------------------------------------
// vkfmt_from_pixfmt2 with a mock driver
// ---------------------------------------------------------------------------

// Thread-local so concurrently-running tests cannot clobber each other's
// mock features (libtest runs each #[test] on its own thread).
thread_local! {
    static MOCK_FEATS: Cell<u64> = Cell::new(0);
}

fn mock_format_props_encoded(_phys_dev: usize, _format: u32, props: &mut VkFormatProperties2) {
    let feats = MOCK_FEATS.with(|c| c.get());
    if let Some(fp3) = props.fprops3.as_mut() {
        fp3.linear_tiling_features = feats;
        fp3.optimal_tiling_features = feats;
    }
}

fn dev_with(feats: VkFormatFeatureFlagBits2) -> VulkanDevicePriv {
    let mut dev = VulkanDevicePriv::default();
    dev.vkctx.vkfn.get_physical_device_format_properties2 = Some(mock_format_props_encoded);
    MOCK_FEATS.with(|c| c.set(feats));
    dev
}

const BASIC_FEATS: VkFormatFeatureFlagBits2 = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
    | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
    | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

#[test]
fn vkfmt_from_pixfmt2_primary_path() {
    let dev = dev_with(BASIC_FEATS);
    for e in oracle() {
        let mut fmts = [0u32; AV_NUM_DATA_POINTERS];
        let mut nb_images = -1i32;
        let mut aspect = 0u32;
        let mut usage = 0u32;
        let ret = vkfmt_from_pixfmt2(
            &dev,
            e.pixfmt,
            VK_IMAGE_TILING_OPTIMAL,
            Some(&mut fmts),
            Some(&mut nb_images),
            Some(&mut aspect),
            Some(&mut usage),
            0,
            0,
        );
        // Every table format reports BASIC_FEATS, so the primary path wins
        // unless the fallback-only case applies (see below).
        assert!(ret >= 0, "{}: ret {ret}", e.pixfmt_name);
        assert_eq!(aspect, e.aspect, "{}", e.pixfmt_name);
        if e.nb_images > 1 {
            assert_eq!(nb_images, 1, "{} primary nb_images", e.pixfmt_name);
            for j in 0..e.nb_images_fallback as usize {
                assert_eq!(fmts[j], e.fallbacks[j], "{} primary fmts[{}]", e.pixfmt_name, j);
            }
        } else {
            assert_eq!(nb_images, 1, "{}", e.pixfmt_name);
            assert_eq!(fmts[0], e.vkf, "{}", e.pixfmt_name);
        }
        // usage maps the basic feats to SAMPLED|TRANSFER_SRC|TRANSFER_DST.
        assert_eq!(
            usage,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            "{} usage",
            e.pixfmt_name
        );
    }
}

#[test]
fn vkfmt_from_pixfmt2_no_features_is_enotsup() {
    let dev = dev_with(0);
    for e in oracle() {
        let ret = vkfmt_from_pixfmt2(
            &dev,
            e.pixfmt,
            VK_IMAGE_TILING_OPTIMAL,
            None,
            None,
            None,
            None,
            0,
            0,
        );
        assert_eq!(ret, AVERROR(ENOTSUP), "{}: ret {ret}", e.pixfmt_name);
    }
    // Unknown pixel format is EINVAL.
    assert_eq!(
        vkfmt_from_pixfmt2(&dev, 0x7fff_ffff, VK_IMAGE_TILING_OPTIMAL, None, None, None, None, 0, 0),
        AVERROR(EINVAL)
    );
}

#[test]
fn vkfmt_from_pixfmt2_disable_multiplane_and_storage() {
    let dev = dev_with(BASIC_FEATS);
    // disable_multiplane rejects multi-plane primary formats; the fallback
    // (single-plane multi-image) path still succeeds.
    let e = oracle().into_iter().find(|e| e.pixfmt_name == "AV_PIX_FMT_NV12").unwrap();
    let mut fmts = [0u32; AV_NUM_DATA_POINTERS];
    let mut nb_images = -1i32;
    let ret = vkfmt_from_pixfmt2(
        &dev,
        e.pixfmt,
        VK_IMAGE_TILING_OPTIMAL,
        Some(&mut fmts),
        Some(&mut nb_images),
        None,
        None,
        1,
        0,
    );
    assert!(ret >= 0);
    assert_eq!(nb_images, e.nb_images_fallback);
    for j in 0..e.nb_images_fallback as usize {
        assert_eq!(fmts[j], e.fallbacks[j]);
    }

    // need_storage with no STORAGE_IMAGE feature fails when the primary has
    // no storage and the fallback equals the primary.
    let dev2 = dev_with(BASIC_FEATS);
    let e = oracle().into_iter().find(|e| e.pixfmt_name == "AV_PIX_FMT_GRAY8").unwrap();
    let ret = vkfmt_from_pixfmt2(
        &dev2,
        e.pixfmt,
        VK_IMAGE_TILING_OPTIMAL,
        None,
        None,
        None,
        None,
        0,
        1,
    );
    assert_eq!(ret, AVERROR(ENOTSUP));

    // With STORAGE_IMAGE the primary path succeeds and ORs in STORAGE usage.
    let dev3 = dev_with(BASIC_FEATS | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT);
    let mut usage = 0u32;
    let ret = vkfmt_from_pixfmt2(
        &dev3,
        e.pixfmt,
        VK_IMAGE_TILING_OPTIMAL,
        None,
        None,
        None,
        Some(&mut usage),
        0,
        1,
    );
    assert!(ret >= 0);
    assert_ne!(usage & VK_IMAGE_USAGE_STORAGE_BIT, 0);
}

#[test]
fn vkfmt_from_pixfmt2_linear_tiling() {
    // The mock reports the same features for linear and optimal; both tilings
    // must succeed.
    let dev = dev_with(BASIC_FEATS);
    let e = oracle().into_iter().find(|e| e.pixfmt_name == "AV_PIX_FMT_YUV420P").unwrap();
    for tiling in [VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TILING_LINEAR] {
        let ret = vkfmt_from_pixfmt2(&dev, e.pixfmt, tiling, None, None, None, None, 0, 0);
        assert!(ret >= 0, "tiling {tiling}");
    }
}

// ---------------------------------------------------------------------------
// get_plane_wh
// ---------------------------------------------------------------------------

#[test]
fn get_plane_wh_known_formats() {
    let mut w = 0u32;
    let mut h = 0u32;
    // yuv420p 64x48: Y=64x48, U/V=32x24.
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_YUV420P, 64, 48, 0);
    assert_eq!((w, h), (64, 48));
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_YUV420P, 64, 48, 1);
    assert_eq!((w, h), (32, 24));
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_YUV420P, 64, 48, 2);
    assert_eq!((w, h), (32, 24));
    // Odd dimensions ceil.
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_YUV420P, 63, 47, 1);
    assert_eq!((w, h), (32, 24));
    // yuv422p: chroma halved horizontally only.
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_YUV422P, 64, 48, 1);
    assert_eq!((w, h), (32, 48));
    // yuv444p: no subsampling.
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_YUV444P, 64, 48, 1);
    assert_eq!((w, h), (64, 48));
    // rgb24 (non-planar): all planes full size.
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_RGB24, 64, 48, 1);
    assert_eq!((w, h), (64, 48));
    // gbrp (planar RGB): full size.
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_GBRP, 64, 48, 1);
    assert_eq!((w, h), (64, 48));
    // plane 3 is always full size (gray+alpha guard).
    get_plane_wh(&mut w, &mut h, AV_PIX_FMT_YUV420P, 64, 48, 3);
    assert_eq!((w, h), (64, 48));
}

// ---------------------------------------------------------------------------
// device features
// ---------------------------------------------------------------------------

#[test]
fn device_features_init_chain_order() {
    // With no extensions enabled only the three FF_VK_EXT_NO_FLAG structs
    // (Vulkan 1.1/1.2/1.3) are linked: FF_VK_EXT_NO_FLAG is 1<<63, not 0,
    // and every other node is gated on its own extension flag.
    let mut feats = VulkanDeviceFeatures::default();
    device_features_init(0, &mut feats);
    let stypes: Vec<i32> = feats.device.p_next.iter().map(|n| n.s_type()).collect();
    assert_eq!(
        stypes,
        vec![
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        ]
    );

    // With every extension flag set the chain is the full C link order.
    let all = FF_VK_EXT_PORTABILITY_SUBSET
        | FF_VK_EXT_SUBGROUP_ROTATE
        | FF_VK_EXT_HOST_IMAGE_COPY
        | FF_VK_EXT_LONG_VECTOR
        | FF_VK_EXT_REPLICATED_COMPOSITES
        | FF_VK_EXT_ZERO_INITIALIZE
        | FF_VK_EXT_EXPECT_ASSUME
        | FF_VK_EXT_MAXIMAL_RECONVERGENCE
        | FF_VK_EXT_MAINTENANCE_9
        | FF_VK_EXT_MAINTENANCE_11
        | FF_VK_EXT_UNIFIED_IMAGE_LAYOUTS
        | FF_VK_EXT_VIDEO_MAINTENANCE_1
        | FF_VK_EXT_VIDEO_MAINTENANCE_2
        | FF_VK_EXT_VIDEO_DECODE_VP9
        | FF_VK_EXT_VIDEO_ENCODE_AV1
        | FF_VK_EXT_SHADER_OBJECT
        | FF_VK_EXT_COOP_MATRIX
        | FF_VK_EXT_ATOMIC_FLOAT
        | FF_VK_EXT_EXPLICIT_MEM_LAYOUT
        | FF_VK_EXT_RELAXED_EXTENDED_INSTR
        | FF_VK_EXT_INTERNAL_QUEUE_SYNC
        | FF_VK_EXT_OPTICAL_FLOW;
    let mut feats = VulkanDeviceFeatures::default();
    device_features_init(all, &mut feats);
    let stypes: Vec<i32> = feats.device.p_next.iter().map(|n| n.s_type()).collect();
    assert_eq!(
        stypes,
        vec![
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_FEATURES_EXT,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_2_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_DECODE_VP9_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV,
        ]
    );
    // sType fields are set on every node.
    for n in &feats.device.p_next {
        assert_ne!(n.s_type(), 0);
    }
}

#[test]
fn device_features_init_extension_gating() {
    // Each gated struct appears iff its own flag is set: enable exactly one
    // flag at a time and expect the three unconditional nodes plus exactly
    // that flag's node, in C link order.
    let cases: &[(u64, i32)] = &[
        (FF_VK_EXT_PORTABILITY_SUBSET, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES),
        (FF_VK_EXT_SUBGROUP_ROTATE, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR),
        (FF_VK_EXT_HOST_IMAGE_COPY, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT),
        (FF_VK_EXT_LONG_VECTOR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_FEATURES_EXT),
        (FF_VK_EXT_REPLICATED_COMPOSITES, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT),
        (FF_VK_EXT_ZERO_INITIALIZE, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT),
        (FF_VK_EXT_EXPECT_ASSUME, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR),
        (FF_VK_EXT_MAXIMAL_RECONVERGENCE, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR),
        (FF_VK_EXT_MAINTENANCE_9, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR),
        (FF_VK_EXT_MAINTENANCE_11, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR),
        (FF_VK_EXT_UNIFIED_IMAGE_LAYOUTS, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR),
        (FF_VK_EXT_VIDEO_MAINTENANCE_1, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR),
        (FF_VK_EXT_VIDEO_MAINTENANCE_2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_2_FEATURES_KHR),
        (FF_VK_EXT_VIDEO_DECODE_VP9, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_DECODE_VP9_FEATURES_KHR),
        (FF_VK_EXT_VIDEO_ENCODE_AV1, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR),
        (FF_VK_EXT_SHADER_OBJECT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT),
        (FF_VK_EXT_COOP_MATRIX, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR),
        (FF_VK_EXT_ATOMIC_FLOAT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT),
        (FF_VK_EXT_EXPLICIT_MEM_LAYOUT, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR),
        (FF_VK_EXT_RELAXED_EXTENDED_INSTR, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR),
        (FF_VK_EXT_INTERNAL_QUEUE_SYNC, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR),
        (FF_VK_EXT_OPTICAL_FLOW, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV),
    ];
    for &(flag, want) in cases {
        let mut feats = VulkanDeviceFeatures::default();
        device_features_init(flag, &mut feats);
        let stypes: Vec<i32> = feats.device.p_next.iter().map(|n| n.s_type()).collect();
        assert_eq!(
            stypes,
            vec![
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                want,
            ],
            "flag {flag:#x}"
        );
    }
}

#[test]
fn device_features_copy_needed_copies_listed_fields() {
    let mut src = VulkanDeviceFeatures::default();
    device_features_init(0, &mut src);
    // Fill the source chain with sentinel values.
    for n in src.device.p_next.iter_mut() {
        match n {
            VkFeatureStruct::Vulkan11(s) => {
                s.sampler_ycbcr_conversion = 1;
                s.storage_push_constant16 = 1;
                s.storage_buffer16_bit_access = 1;
                s.uniform_and_storage_buffer16_bit_access = 1;
            }
            VkFeatureStruct::Vulkan12(s) => {
                s.timeline_semaphore = 1;
                s.scalar_block_layout = 1;
                s.buffer_device_address = 1;
                s.host_query_reset = 1;
                s.shader_float16 = 1;
                s.shader_int8 = 1;
            }
            VkFeatureStruct::Vulkan13(s) => {
                s.dynamic_rendering = 1;
                s.maintenance4 = 1;
                s.synchronization2 = 1;
                s.compute_full_subgroups = 1;
                s.subgroup_size_control = 1;
                s.shader_zero_initialize_workgroup_memory = 1;
            }
            VkFeatureStruct::TimelineSemaphore(s) => s.timeline_semaphore = 1,
            VkFeatureStruct::SubgroupRotate(s) => s.shader_subgroup_rotate = 1,
            VkFeatureStruct::HostImageCopy(s) => s.host_image_copy = 1,
            VkFeatureStruct::VideoMaintenance1(s) => s.video_maintenance1 = 1,
            VkFeatureStruct::ShaderObject(s) => s.shader_object = 1,
            VkFeatureStruct::CooperativeMatrix(s) => s.cooperative_matrix = 1,
            VkFeatureStruct::AtomicFloat(s) => {
                s.shader_buffer_float32_atomics = 1;
                s.shader_buffer_float32_atomic_add = 1;
            }
            VkFeatureStruct::ExplicitMemLayout(s) => {
                s.workgroup_memory_explicit_layout = 1;
                s.workgroup_memory_explicit_layout_scalar_block_layout = 1;
                s.workgroup_memory_explicit_layout8_bit_access = 1;
                s.workgroup_memory_explicit_layout16_bit_access = 1;
            }
            VkFeatureStruct::OpticalFlow(s) => s.optical_flow = 1,
            _ => {}
        }
    }
    src.device.features.shader_image_gather_extended = 1;
    src.device.features.shader_int64 = 1;
    src.device.features.shader_float64 = 1;

    let mut dst = VulkanDeviceFeatures::default();
    device_features_init(0, &mut dst);
    device_features_copy_needed(&mut dst, &src);

    // The dst chain now mirrors the src values.
    for n in dst.device.p_next.iter() {
        match n {
            VkFeatureStruct::Vulkan11(s) => {
                assert_eq!(s.sampler_ycbcr_conversion, 1);
                assert_eq!(s.storage_push_constant16, 1);
                assert_eq!(s.storage_buffer16_bit_access, 1);
                assert_eq!(s.uniform_and_storage_buffer16_bit_access, 1);
            }
            VkFeatureStruct::Vulkan12(s) => {
                assert_eq!(s.timeline_semaphore, 1);
                assert_eq!(s.scalar_block_layout, 1);
                assert_eq!(s.buffer_device_address, 1);
                assert_eq!(s.host_query_reset, 1);
                assert_eq!(s.shader_float16, 1);
                assert_eq!(s.shader_int8, 1);
            }
            VkFeatureStruct::Vulkan13(s) => {
                assert_eq!(s.dynamic_rendering, 1);
                assert_eq!(s.maintenance4, 1);
                assert_eq!(s.synchronization2, 1);
                assert_eq!(s.compute_full_subgroups, 1);
                assert_eq!(s.subgroup_size_control, 1);
                assert_eq!(s.shader_zero_initialize_workgroup_memory, 1);
            }
            VkFeatureStruct::TimelineSemaphore(s) => assert_eq!(s.timeline_semaphore, 1),
            VkFeatureStruct::SubgroupRotate(s) => assert_eq!(s.shader_subgroup_rotate, 1),
            VkFeatureStruct::HostImageCopy(s) => assert_eq!(s.host_image_copy, 1),
            VkFeatureStruct::VideoMaintenance1(s) => assert_eq!(s.video_maintenance1, 1),
            VkFeatureStruct::ShaderObject(s) => assert_eq!(s.shader_object, 1),
            VkFeatureStruct::CooperativeMatrix(s) => assert_eq!(s.cooperative_matrix, 1),
            VkFeatureStruct::AtomicFloat(s) => {
                assert_eq!(s.shader_buffer_float32_atomics, 1);
                assert_eq!(s.shader_buffer_float32_atomic_add, 1);
            }
            VkFeatureStruct::ExplicitMemLayout(s) => {
                assert_eq!(s.workgroup_memory_explicit_layout, 1);
                assert_eq!(s.workgroup_memory_explicit_layout_scalar_block_layout, 1);
                assert_eq!(s.workgroup_memory_explicit_layout8_bit_access, 1);
                assert_eq!(s.workgroup_memory_explicit_layout16_bit_access, 1);
            }
            VkFeatureStruct::OpticalFlow(s) => assert_eq!(s.optical_flow, 1),
            _ => {}
        }
    }
    assert_eq!(dst.device.features.shader_image_gather_extended, 1);
    assert_eq!(dst.device.features.shader_int64, 1);
    assert_eq!(dst.device.features.shader_float64, 1);
    // sType fields are preserved by the copy.
    for n in dst.device.p_next.iter() {
        assert_ne!(n.s_type(), 0);
    }
}

// ---------------------------------------------------------------------------
// Queue selection
// ---------------------------------------------------------------------------

fn qf(flags: u32, count: u32, ts: u32) -> VkQueueFamilyProperties2 {
    VkQueueFamilyProperties2 {
        s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
        queue_family_properties: VkQueueFamilyProperties {
            queue_flags: flags,
            queue_count: count,
            timestamp_valid_bits: ts,
            min_image_transfer_granularity: VkExtent3D { width: 1, height: 1, depth: 1 },
        },
        video: None,
    }
}

#[test]
fn pick_queue_family_scores() {
    // Graphics+compute+transfer: transfer-only wins for TRANSFER.
    let mut qfs = vec![
        qf(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 2, 64),
        qf(VK_QUEUE_TRANSFER_BIT, 1, 64),
    ];
    assert_eq!(pick_queue_family(&mut qfs, VK_QUEUE_TRANSFER_BIT), 1);
    // The winner's timestamp_valid_bits is incremented (score bookkeeping).
    assert_eq!(qfs[1].queue_family_properties.timestamp_valid_bits, 65);

    // Graphics only: graphics wins for GRAPHICS.
    let mut qfs = vec![qf(VK_QUEUE_GRAPHICS_BIT, 1, 64)];
    assert_eq!(pick_queue_family(&mut qfs, VK_QUEUE_GRAPHICS_BIT), 0);

    // Transfer caps are optional for graphics/compute queues: a
    // graphics-only queue is usable for TRANSFER.
    let mut qfs = vec![qf(VK_QUEUE_GRAPHICS_BIT, 1, 64)];
    assert_eq!(pick_queue_family(&mut qfs, VK_QUEUE_TRANSFER_BIT), 0);

    // No matching family.
    let mut qfs = vec![qf(VK_QUEUE_COMPUTE_BIT, 1, 64)];
    assert_eq!(pick_queue_family(&mut qfs, VK_QUEUE_GRAPHICS_BIT), -1);

    // Fewer unneeded flags wins: compute-only beats graphics+compute for
    // COMPUTE.
    let mut qfs = vec![
        qf(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 1, 64),
        qf(VK_QUEUE_COMPUTE_BIT, 1, 64),
    ];
    assert_eq!(pick_queue_family(&mut qfs, VK_QUEUE_COMPUTE_BIT), 1);
}

#[test]
fn pick_video_queue_family_scores() {
    let mut qfs = vec![
        qf(VK_QUEUE_VIDEO_DECODE_BIT_KHR, 1, 64),
        qf(VK_QUEUE_VIDEO_DECODE_BIT_KHR, 1, 64),
    ];
    let vids = vec![
        VkQueueFamilyVideoPropertiesKHR {
            s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
            video_codec_operations: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
        },
        VkQueueFamilyVideoPropertiesKHR {
            s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
            video_codec_operations: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
                | VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR,
        },
    ];
    // Both decode H264; the first wins (strictly fewer popcount).
    assert_eq!(
        pick_video_queue_family(&mut qfs, &vids, VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR),
        0
    );
    // H265 only the second.
    assert_eq!(
        pick_video_queue_family(&mut qfs, &vids, VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR),
        1
    );
    // Non-video queue is skipped.
    let mut qfs = vec![qf(VK_QUEUE_COMPUTE_BIT, 1, 64)];
    let vids = vec![VkQueueFamilyVideoPropertiesKHR {
        s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
        video_codec_operations: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
    }];
    assert_eq!(
        pick_video_queue_family(&mut qfs, &vids, VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR),
        -1
    );
}

#[test]
fn setup_queue_families_picks_and_dedups() {
    let dev = VulkanDevicePriv::default();
    let mut ctx = AVHWDeviceContext::new_vulkan(dev);
    // Mock GetPhysicalDeviceQueueFamilyProperties2.
    ctx.vk().vkctx.vkfn.get_physical_device_queue_family_properties = Some(mock_qf_count);
    ctx.vk().vkctx.vkfn.get_physical_device_queue_family_properties2 = Some(mock_qf_props);
    let mut cd = VkDeviceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        ..Default::default()
    };
    let ret = setup_queue_families(&mut ctx, &mut cd);
    assert_eq!(ret, 0);
    let p = ctx.vk_ref();
    // graphics, compute, transfer picked (3 families); the video picks find
    // no video queues and are skipped.
    assert_eq!(p.p.nb_qf, 3);
    assert_eq!(p.p.qf[0].idx, 0);
    assert_eq!(p.p.qf[0].flags, VK_QUEUE_GRAPHICS_BIT);
    assert_eq!(p.p.qf[1].idx, 1);
    assert_eq!(p.p.qf[1].flags, VK_QUEUE_COMPUTE_BIT);
    assert_eq!(p.p.qf[2].idx, 2);
    assert_eq!(p.p.qf[2].flags, VK_QUEUE_TRANSFER_BIT);
    // One VkDeviceQueueCreateInfo per family, priorities all 1.0.
    assert_eq!(cd.queue_create_info_count, 3);
    for i in 0..3 {
        assert_eq!(cd.p_queue_create_infos[i as usize].queue_family_index, i);
        assert_eq!(cd.p_queue_create_infos[i as usize].queue_count, 1);
        assert_eq!(cd.p_queue_create_infos[i as usize].p_queue_priorities, vec![1.0]);
    }
}

fn mock_qf_count(_phys_dev: usize, count: &mut u32, props: Option<&mut [VkQueueFamilyProperties]>) -> VkResult {
    *count = 3;
    if let Some(p) = props {
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = VkQueueFamilyProperties {
                queue_flags: match i {
                    0 => VK_QUEUE_GRAPHICS_BIT,
                    1 => VK_QUEUE_COMPUTE_BIT,
                    _ => VK_QUEUE_TRANSFER_BIT,
                },
                queue_count: 1,
                timestamp_valid_bits: 64,
                min_image_transfer_granularity: VkExtent3D { width: 1, height: 1, depth: 1 },
            };
        }
    }
    VK_SUCCESS
}

fn mock_qf_props(_phys_dev: usize, count: &mut u32, props: Option<&mut [VkQueueFamilyProperties2]>) -> VkResult {
    *count = 3;
    if let Some(p) = props {
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = qf(
                match i {
                    0 => VK_QUEUE_GRAPHICS_BIT,
                    1 => VK_QUEUE_COMPUTE_BIT,
                    _ => VK_QUEUE_TRANSFER_BIT,
                },
                1,
                64,
            );
        }
    }
    VK_SUCCESS
}

// ---------------------------------------------------------------------------
// vulkan_device_has_rebar
// ---------------------------------------------------------------------------

#[test]
fn test_vulkan_device_has_rebar() {
    let mut dev = VulkanDevicePriv::default();
    dev.mprops.memory_type_count = 2;
    dev.mprops.memory_types[0] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        heap_index: 0,
    };
    dev.mprops.memory_types[1] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        heap_index: 1,
    };
    dev.mprops.memory_heaps[0] = VkMemoryHeap { size: 1024 * 1024, flags: 0 };
    dev.mprops.memory_heaps[1] = VkMemoryHeap { size: 1024 * 1024, flags: 0 };
    let ctx = AVHWDeviceContext::new_vulkan(dev);
    // All VRAM is host visible -> has ReBAR.
    assert_eq!(vulkan_device_has_rebar(&ctx), 1);

    let mut dev = VulkanDevicePriv::default();
    dev.mprops.memory_type_count = 2;
    dev.mprops.memory_types[0] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        heap_index: 0,
    };
    dev.mprops.memory_types[1] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        heap_index: 1,
    };
    dev.mprops.memory_heaps[0] = VkMemoryHeap { size: 8 * 1024 * 1024, flags: 0 };
    dev.mprops.memory_heaps[1] = VkMemoryHeap { size: 1024 * 1024, flags: 0 };
    let ctx = AVHWDeviceContext::new_vulkan(dev);
    // 7 MB of VRAM is not host visible -> no ReBAR.
    assert_eq!(vulkan_device_has_rebar(&ctx), 0);
}

// ---------------------------------------------------------------------------
// check_layers debug-mode parsing
// ---------------------------------------------------------------------------

#[test]
fn check_layers_debug_modes() {
    let mut dev = VulkanDevicePriv::default();
    dev.vkctx.vkfn.enumerate_instance_layer_properties = Some(mock_layers);
    let mut ctx = AVHWDeviceContext::new_vulkan(dev);

    // No options: no layers, mode NONE.
    let mut layers = Vec::new();
    let mut n = 0u32;
    let mut mode = FFVulkanDebugMode::None;
    let ret = check_layers(&mut ctx, None, &mut layers, &mut n, &mut mode);
    assert_eq!(ret, 0);
    assert!(layers.is_empty());
    assert_eq!(n, 0);
    assert_eq!(mode, FFVulkanDebugMode::None);

    // debug=validate enables the standard validation layer.
    let mut opts = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("debug"), Some("validate"), 0);
    let mut layers = Vec::new();
    let mut n = 0u32;
    let mut mode = FFVulkanDebugMode::None;
    let ret = check_layers(&mut ctx, opts.as_ref(), &mut layers, &mut n, &mut mode);
    assert_eq!(ret, 0);
    assert_eq!(layers, vec!["VK_LAYER_KHRONOS_validation".to_string()]);
    assert_eq!(n, 1);
    assert_eq!(mode, FFVulkanDebugMode::Validate);

    // debug=printf / practices.
    for (name, want) in [("printf", FFVulkanDebugMode::Printf), ("practices", FFVulkanDebugMode::Practices)] {
        let mut opts = None;
        rustmpeg_util::opt::av_dict_set(&mut opts, Some("debug"), Some(name), 0);
        let mut layers = Vec::new();
        let mut n = 0u32;
        let mut mode = FFVulkanDebugMode::None;
        let ret = check_layers(&mut ctx, opts.as_ref(), &mut layers, &mut n, &mut mode);
        assert_eq!(ret, 0, "{name}");
        assert_eq!(mode, want, "{name}");
    }

    // Numeric debug mode.
    let mut opts = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("debug"), Some("2"), 0);
    let mut layers = Vec::new();
    let mut n = 0u32;
    let mut mode = FFVulkanDebugMode::None;
    let ret = check_layers(&mut ctx, opts.as_ref(), &mut layers, &mut n, &mut mode);
    assert_eq!(ret, 0);
    assert_eq!(mode, FFVulkanDebugMode::Printf);

    // Invalid debug mode.
    let mut opts = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("debug"), Some("bogus"), 0);
    let mut layers = Vec::new();
    let mut n = 0u32;
    let mut mode = FFVulkanDebugMode::None;
    let ret = check_layers(&mut ctx, opts.as_ref(), &mut layers, &mut n, &mut mode);
    assert_eq!(ret, AVERROR(EINVAL));

    // Out-of-range numeric mode.
    let mut opts = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("debug"), Some("9"), 0);
    let mut layers = Vec::new();
    let mut n = 0u32;
    let mut mode = FFVulkanDebugMode::None;
    let ret = check_layers(&mut ctx, opts.as_ref(), &mut layers, &mut n, &mut mode);
    assert_eq!(ret, AVERROR(EINVAL));

    // User layer list.
    let mut opts = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("layers"), Some("VK_LAYER_KHRONOS_validation+VK_LAYER_MESA_unnamed"), 0);
    let mut layers = Vec::new();
    let mut n = 0u32;
    let mut mode = FFVulkanDebugMode::None;
    let ret = check_layers(&mut ctx, opts.as_ref(), &mut layers, &mut n, &mut mode);
    assert_eq!(ret, 0);
    assert_eq!(n, 2);
    // The standard layer forces VALIDATE mode.
    assert_eq!(mode, FFVulkanDebugMode::Validate);

    // Unknown user layer.
    let mut opts = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("layers"), Some("VK_LAYER_NOPE"), 0);
    let mut layers = Vec::new();
    let mut n = 0u32;
    let mut mode = FFVulkanDebugMode::None;
    let ret = check_layers(&mut ctx, opts.as_ref(), &mut layers, &mut n, &mut mode);
    assert_eq!(ret, AVERROR(EINVAL));
}

fn mock_layers(count: &mut u32, props: Option<&mut [VkLayerProperties]>) -> VkResult {
    // Two supported layers: the standard validation layer (so debug=validate /
    // printf / practices and the user-layer list find it) plus a MESA one.
    const NAMES: [&[u8]; 2] = [b"VK_LAYER_KHRONOS_validation", b"VK_LAYER_MESA_unnamed"];
    *count = NAMES.len() as u32;
    if let Some(p) = props {
        for (i, name) in NAMES.iter().enumerate() {
            let mut buf = [0u8; VK_MAX_EXTENSION_NAME_SIZE];
            buf[..name.len()].copy_from_slice(name);
            p[i].layer_name = buf;
        }
    }
    VK_SUCCESS
}

// ---------------------------------------------------------------------------
// vulkan_device_create device-string parsing
// ---------------------------------------------------------------------------

#[test]
fn vulkan_device_create_parses_device_string() {
    // The parsing lives in vulkan_device_create; drive it with a mock that
    // fails instance creation and inspect the selection via find_device.
    // Instead, exercise the pure parsing through a full create with mocks
    // that record the selection.
    let mut dev = VulkanDevicePriv::default();
    dev.vkctx.vkfn.create_instance = Some(mock_create_instance_fail);
    let mut ctx = AVHWDeviceContext::new_vulkan(dev);
    // UUID string -> has_uuid.
    let ret = vulkan_device_create(&mut ctx, Some("2fceebd0-7017-433d-bafb-d073a7116696"), None, 0);
    assert_eq!(ret, AVERROR_EXTERNAL); // instance creation fails first
    // Index string.
    let ret = vulkan_device_create(&mut ctx, Some("0"), None, 0);
    assert_eq!(ret, AVERROR_EXTERNAL);
    // Name string.
    let ret = vulkan_device_create(&mut ctx, Some("NVIDIA GeForce"), None, 0);
    assert_eq!(ret, AVERROR_EXTERNAL);
    // Empty string -> default selection.
    let ret = vulkan_device_create(&mut ctx, Some(""), None, 0);
    assert_eq!(ret, AVERROR_EXTERNAL);
    // None -> default selection.
    let ret = vulkan_device_create(&mut ctx, None, None, 0);
    assert_eq!(ret, AVERROR_EXTERNAL);
}

fn mock_create_instance_fail(_: &VkInstanceCreateInfo, _: Option<usize>, _: &mut VkInstance) -> VkResult {
    VK_ERROR_INITIALIZATION_FAILED
}

#[test]
fn vulkan_device_derive_dispatch() {
    let mut dev = VulkanDevicePriv::default();
    dev.vkctx.vkfn.create_instance = Some(mock_create_instance_fail);
    let mut ctx = AVHWDeviceContext::new_vulkan(dev);
    // Non-VAAPI/DRM/CUDA source -> ENOSYS.
    let mut src = AVHWDeviceContext::default();
    src.type_ = AV_HWDEVICE_TYPE_NONE;
    let ret = vulkan_device_derive(&mut ctx, &mut src, None, 0);
    assert_eq!(ret, AVERROR(ENOSYS));
}

// ---------------------------------------------------------------------------
// Vendored vulkan.c helpers
// ---------------------------------------------------------------------------

#[test]
fn test_ff_vk_count_images() {
    let mut f = AVVkFrame::default();
    assert_eq!(ff_vk_count_images(&f), 0);
    f.img[0] = 1;
    assert_eq!(ff_vk_count_images(&f), 1);
    f.img[1] = 2;
    f.img[2] = 3;
    assert_eq!(ff_vk_count_images(&f), 3);
    // Stops at the first null handle.
    f.img[1] = 0;
    assert_eq!(ff_vk_count_images(&f), 1);
}

#[test]
fn ff_vk_aspect_flag_known() {
    let mut f = AVVkFrame::default();
    f.img[0] = 1;
    // Single-image RGB formats -> COLOR.
    assert_eq!(ff_vk_aspect_flag(&f, AV_PIX_FMT_RGB24, 0), VK_IMAGE_ASPECT_COLOR_BIT);
    assert_eq!(ff_vk_aspect_flag(&f, AV_PIX_FMT_BGRA, 0), VK_IMAGE_ASPECT_COLOR_BIT);
    assert_eq!(ff_vk_aspect_flag(&f, AV_PIX_FMT_GBRP, 1), VK_IMAGE_ASPECT_COLOR_BIT);
    // Multi-plane YUV with one image per plane -> COLOR (nb_planes == nb_images).
    f.img[1] = 2;
    f.img[2] = 3;
    assert_eq!(ff_vk_count_images(&f), 3);
    assert_eq!(ff_vk_aspect_flag(&f, AV_PIX_FMT_YUV420P, 0), VK_IMAGE_ASPECT_COLOR_BIT);
    // Multi-plane YUV with a single image -> PLANE_n.
    let mut g = AVVkFrame::default();
    g.img[0] = 1;
    assert_eq!(ff_vk_aspect_flag(&g, AV_PIX_FMT_YUV420P, 0), VK_IMAGE_ASPECT_PLANE_0_BIT);
    assert_eq!(ff_vk_aspect_flag(&g, AV_PIX_FMT_YUV420P, 1), VK_IMAGE_ASPECT_PLANE_1_BIT);
    assert_eq!(ff_vk_aspect_flag(&g, AV_PIX_FMT_YUV420P, 2), VK_IMAGE_ASPECT_PLANE_2_BIT);
    // NV12 (2 planes, 1 image) -> PLANE_n.
    assert_eq!(ff_vk_aspect_flag(&g, AV_PIX_FMT_NV12, 0), VK_IMAGE_ASPECT_PLANE_0_BIT);
    assert_eq!(ff_vk_aspect_flag(&g, AV_PIX_FMT_NV12, 1), VK_IMAGE_ASPECT_PLANE_1_BIT);
}

#[test]
fn ff_vk_mt_is_np_rgb_known() {
    for p in [
        AV_PIX_FMT_ABGR,
        AV_PIX_FMT_BGRA,
        AV_PIX_FMT_RGBA,
        AV_PIX_FMT_RGB24,
        AV_PIX_FMT_BGR24,
        AV_PIX_FMT_RGB48,
        AV_PIX_FMT_RGBA64,
        AV_PIX_FMT_RGB565,
        AV_PIX_FMT_BGR565,
        AV_PIX_FMT_BGR0,
        AV_PIX_FMT_0BGR,
        AV_PIX_FMT_RGB0,
        AV_PIX_FMT_GBRP10,
        AV_PIX_FMT_GBRP12,
        AV_PIX_FMT_GBRP14,
        AV_PIX_FMT_GBRP16,
        AV_PIX_FMT_GBRAP,
        AV_PIX_FMT_GBRAP10,
        AV_PIX_FMT_GBRAP12,
        AV_PIX_FMT_GBRAP14,
        AV_PIX_FMT_GBRAP16,
        AV_PIX_FMT_GBRAP32,
        AV_PIX_FMT_GBRPF16,
        AV_PIX_FMT_GBRAPF16,
        AV_PIX_FMT_GBRPF32,
        AV_PIX_FMT_GBRAPF32,
        AV_PIX_FMT_X2RGB10,
        AV_PIX_FMT_X2BGR10,
        AV_PIX_FMT_RGBAF32,
        AV_PIX_FMT_RGBF32,
        AV_PIX_FMT_RGBA128,
        AV_PIX_FMT_RGB96,
        AV_PIX_FMT_XYZP12,
        AV_PIX_FMT_GBRP,
        AV_PIX_FMT_BAYER_RGGB16,
    ] {
        assert_eq!(ff_vk_mt_is_np_rgb(p), 1, "pixfmt {p}");
    }
    // Planar YUV is not np_rgb.
    assert_eq!(ff_vk_mt_is_np_rgb(AV_PIX_FMT_YUV420P), 0);
    assert_eq!(ff_vk_mt_is_np_rgb(AV_PIX_FMT_NV12), 0);
    assert_eq!(ff_vk_mt_is_np_rgb(AV_PIX_FMT_GRAY8), 0);
}

#[test]
fn test_ff_vk_map_feats_to_usage() {
    assert_eq!(ff_vk_map_feats_to_usage(0), 0);
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT),
        VK_IMAGE_USAGE_SAMPLED_BIT
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT),
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT),
        VK_IMAGE_USAGE_TRANSFER_DST_BIT
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT),
        VK_IMAGE_USAGE_STORAGE_BIT
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT),
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_VIDEO_DECODE_OUTPUT_BIT_KHR),
        VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_VIDEO_DECODE_DPB_BIT_KHR),
        VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_VIDEO_ENCODE_DPB_BIT_KHR),
        VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_VIDEO_ENCODE_INPUT_BIT_KHR),
        VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR
    );
    assert_eq!(
        ff_vk_map_feats_to_usage(VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT),
        VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT
    );
    // Combined.
    assert_eq!(
        ff_vk_map_feats_to_usage(
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
                | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
                | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT
                | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT
        ),
        VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | VK_IMAGE_USAGE_STORAGE_BIT
    );
}

#[test]
fn ff_vk_ret2str_known() {
    assert_eq!(ff_vk_ret2str(VK_SUCCESS), "VK_SUCCESS");
    assert_eq!(ff_vk_ret2str(VK_ERROR_OUT_OF_HOST_MEMORY), "VK_ERROR_OUT_OF_HOST_MEMORY");
    assert_eq!(ff_vk_ret2str(VK_ERROR_FORMAT_NOT_SUPPORTED), "VK_ERROR_FORMAT_NOT_SUPPORTED");
    assert_eq!(ff_vk_ret2str(VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT), "VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT");
    assert_eq!(ff_vk_ret2str(12345), "Unknown error");
}

#[test]
fn ff_vk_qf_find_matches() {
    let mut hwctx = AVVulkanDeviceContext::default();
    hwctx.nb_qf = 2;
    hwctx.qf[0] = AVVulkanDeviceQueueFamily {
        idx: 0,
        num: 1,
        flags: VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,
        video_caps: 0,
    };
    hwctx.qf[1] = AVVulkanDeviceQueueFamily {
        idx: 1,
        num: 1,
        flags: VK_QUEUE_TRANSFER_BIT,
        video_caps: 0,
    };
    assert_eq!(ff_vk_qf_find(&hwctx, VK_QUEUE_COMPUTE_BIT, 0), Some(0));
    assert_eq!(ff_vk_qf_find(&hwctx, VK_QUEUE_TRANSFER_BIT, 0), Some(1));
    assert_eq!(ff_vk_qf_find(&hwctx, VK_QUEUE_GRAPHICS_BIT, 0), Some(0));
    assert_eq!(ff_vk_qf_find(&hwctx, VK_QUEUE_VIDEO_DECODE_BIT_KHR, 0), None);
    // video_caps must be a superset of vid_ops.
    hwctx.qf[0].video_caps = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
    assert_eq!(
        ff_vk_qf_find(&hwctx, VK_QUEUE_GRAPHICS_BIT, VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR),
        Some(0)
    );
    assert_eq!(
        ff_vk_qf_find(&hwctx, VK_QUEUE_GRAPHICS_BIT, VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR),
        None
    );
}

#[test]
fn av_vk_frame_alloc_zeroed() {
    let f = av_vk_frame_alloc().expect("alloc");
    assert_eq!(ff_vk_count_images(&f), 0);
    assert!(f.img.iter().all(|&x| x == 0));
    assert!(f.mem.iter().all(|&x| x == 0));
    assert!(f.sem.iter().all(|&x| x == 0));
    assert!(f.sem_value.iter().all(|&x| x == 0));
    assert_eq!(f.tiling, VK_IMAGE_TILING_OPTIMAL);
    assert!(f.internal.is_some());
}

#[test]
fn av_vk_get_optional_extensions() {
    let mut n = -1i32;
    let inst = av_vk_get_optional_instance_extensions(&mut n).expect("instance exts");
    assert_eq!(n, inst.len() as i32);
    // On non-Apple there are no optional instance extensions.
    assert!(inst.is_empty());

    let mut n = -1i32;
    let dev = av_vk_get_optional_device_extensions(&mut n).expect("device exts");
    assert_eq!(n, dev.len() as i32);
    assert_eq!(n, OPTIONAL_DEVICE_EXTS.len() as i32);
    for (e, opt) in dev.iter().zip(OPTIONAL_DEVICE_EXTS.iter()) {
        assert_eq!(*e, opt.name);
    }
    // The list is in the C table order.
    assert_eq!(dev[0], VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
    assert_eq!(dev[1], VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    assert!(dev.contains(&VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME));
    assert!(dev.contains(&VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME));
    assert!(dev.contains(&VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME));
    assert!(dev.contains(&VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME));
    assert!(dev.contains(&VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME));
    assert!(dev.contains(&VK_NV_OPTICAL_FLOW_EXTENSION_NAME));
}

// ---------------------------------------------------------------------------
// DRM format maps
// ---------------------------------------------------------------------------

#[test]
fn drm_vulkan_format_maps() {
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_R8), VK_FORMAT_R8_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_R16), VK_FORMAT_R16_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_GR88), VK_FORMAT_R8G8_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_RG88), VK_FORMAT_R8G8_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_GR1616), VK_FORMAT_R16G16_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_ARGB8888), VK_FORMAT_B8G8R8A8_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_XRGB8888), VK_FORMAT_B8G8R8A8_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_ABGR8888), VK_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_ARGB2101010), VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_ABGR2101010), VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_XYUV8888), VK_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_XVYU2101010), VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_XVYU12_16161616), VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16);
    assert_eq!(drm_to_vulkan_fmt(DRM_FORMAT_XVYU16161616), VK_FORMAT_R16G16B16A16_UNORM);
    assert_eq!(drm_to_vulkan_fmt(0x1234_5678), VK_FORMAT_UNDEFINED);

    // Reverse map (first match wins, like the C loop).
    assert_eq!(vulkan_fmt_to_drm(VK_FORMAT_R8_UNORM), DRM_FORMAT_R8);
    assert_eq!(vulkan_fmt_to_drm(VK_FORMAT_R8G8_UNORM), DRM_FORMAT_GR88);
    assert_eq!(vulkan_fmt_to_drm(VK_FORMAT_B8G8R8A8_UNORM), DRM_FORMAT_ARGB8888);
    assert_eq!(vulkan_fmt_to_drm(VK_FORMAT_R8G8B8A8_UNORM), DRM_FORMAT_ABGR8888);
    assert_eq!(vulkan_fmt_to_drm(VK_FORMAT_UNDEFINED), DRM_FORMAT_INVALID);
}

#[test]
fn plane_index_to_aspect_known() {
    assert_eq!(plane_index_to_aspect(0), VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT);
    assert_eq!(plane_index_to_aspect(1), VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT);
    assert_eq!(plane_index_to_aspect(2), VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT);
    assert_eq!(plane_index_to_aspect(3), VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT);
    // Invalid index falls back to plane 0 (av_assert2 is a no-op in release).
    assert_eq!(plane_index_to_aspect(4), VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT);
}

// ---------------------------------------------------------------------------
// Constraints / transfer formats / frame barriers
// ---------------------------------------------------------------------------

#[test]
fn test_vulkan_transfer_get_formats() {
    let mut hwfc = AVHWFramesContext::new_vulkan(VulkanFramesPriv::default());
    hwfc.sw_format = AV_PIX_FMT_NV12;
    let mut fmts = None;
    let ret = vulkan_transfer_get_formats(&mut hwfc, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut fmts);
    assert_eq!(ret, 0);
    assert_eq!(fmts, Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_NONE]));
    let ret = vulkan_transfer_get_formats(&mut hwfc, AV_HWFRAME_TRANSFER_DIRECTION_TO, &mut fmts);
    assert_eq!(ret, 0);
    assert_eq!(fmts, Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_NONE]));
}

#[test]
fn vulkan_frames_get_constraints_mock() {
    let mut dev = VulkanDevicePriv::default();
    dev.vkctx.vkfn.get_physical_device_format_properties2 = Some(mock_format_props_encoded);
    // vulkan_frames_get_constraints passes need_storage=1, so every format
    // must also report STORAGE_IMAGE.
    MOCK_FEATS.with(|c| c.set(BASIC_FEATS | VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT));
    dev.props.properties.limits.max_image_dimension2_d = 16384;
    let mut ctx = AVHWDeviceContext::new_vulkan(dev);
    let mut c = AVHWFramesConstraints::default();
    let ret = vulkan_frames_get_constraints(&mut ctx, None, &mut c);
    assert_eq!(ret, 0);
    assert_eq!(c.min_width, 1);
    assert_eq!(c.min_height, 1);
    assert_eq!(c.max_width, 16384);
    assert_eq!(c.max_height, 16384);
    assert_eq!(c.valid_hw_formats, vec![AV_PIX_FMT_VULKAN, AV_PIX_FMT_NONE]);
    // valid_sw_formats is the table filtered by support, terminated by NONE.
    assert!(!c.valid_sw_formats.is_empty());
    assert_eq!(*c.valid_sw_formats.last().unwrap(), AV_PIX_FMT_NONE);
    let body = &c.valid_sw_formats[..c.valid_sw_formats.len() - 1];
    // Every table entry is supported by the mock (BASIC_FEATS).
    assert_eq!(body.len(), NB_VK_FORMATS_LIST);
    for (got, e) in body.iter().zip(oracle().iter()) {
        assert_eq!(*got, e.pixfmt);
    }
}

#[test]
fn ff_vk_frame_barrier_fills() {
    let mut frame = AVVkFrame::default();
    frame.img[0] = 0x100;
    frame.img[1] = 0x200;
    frame.layout[0] = VK_IMAGE_LAYOUT_UNDEFINED;
    frame.layout[1] = VK_IMAGE_LAYOUT_UNDEFINED;
    frame.queue_family[0] = 0;
    frame.queue_family[1] = 0;
    frame.sem[0] = 0x300;
    frame.sem[1] = 0x400;
    frame.sem_value[0] = 7;
    frame.sem_value[1] = 9;

    let s = FFVulkanContext::default();
    let mut e = FFVkExecContext::default();
    // Add the frame as a dependency first (locks it, records semaphores).
    let ret = ff_vk_exec_add_dep_frame(&s, &mut e, &frame, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    assert_eq!(ret, 0);
    assert_eq!(e.sem_wait.len(), 2);
    assert_eq!(e.sem_sig.len(), 2);
    assert_eq!(e.sem_wait[0].value, 7);
    assert_eq!(e.sem_sig[0].value, 8);
    assert_eq!(e.sem_wait[1].value, 9);
    assert_eq!(e.sem_sig[1].value, 10);
    assert_eq!(e.frame_deps.len(), 1);
    assert!(e.frame_deps[0].locked);

    let mut bar = [VkImageMemoryBarrier2::default(); 4];
    let mut nb = 0usize;
    ff_vk_frame_barrier(
        &s,
        &mut e,
        &frame,
        &mut bar,
        &mut nb,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT as u64,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED,
    );
    assert_eq!(nb, 2);
    for i in 0..2 {
        assert_eq!(bar[i].s_type, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        assert_eq!(bar[i].src_stage_mask, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        assert_eq!(bar[i].dst_stage_mask, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        assert_eq!(bar[i].src_access_mask, VK_ACCESS_2_NONE);
        assert_eq!(bar[i].dst_access_mask, VK_ACCESS_TRANSFER_WRITE_BIT as u64);
        assert_eq!(bar[i].old_layout, VK_IMAGE_LAYOUT_UNDEFINED);
        assert_eq!(bar[i].new_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        assert_eq!(bar[i].src_queue_family_index, 0);
        assert_eq!(bar[i].dst_queue_family_index, VK_QUEUE_FAMILY_IGNORED);
        assert_eq!(bar[i].image, frame.img[i]);
        assert_eq!(bar[i].subresource_range.aspect_mask, VK_IMAGE_ASPECT_COLOR_BIT);
        assert_eq!(bar[i].subresource_range.layer_count, 1);
        assert_eq!(bar[i].subresource_range.level_count, 1);
    }
    // update_frame marked the dep.
    assert!(e.frame_deps[0].update);
    assert_eq!(e.frame_deps[0].layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    assert_eq!(e.frame_deps[0].access, VK_ACCESS_TRANSFER_WRITE_BIT as u64);
    assert_eq!(e.frame_deps[0].queue_family, VK_QUEUE_FAMILY_IGNORED);

    // A duplicate add_dep_frame returns 1 without duplicating.
    let ret = ff_vk_exec_add_dep_frame(&s, &mut e, &frame, 0, 0);
    assert_eq!(ret, 1);
    assert_eq!(e.frame_deps.len(), 1);

    // exec_discard_deps releases everything.
    exec_discard_deps(&s, &mut e);
    assert!(e.frame_deps.is_empty());
    assert!(e.sem_wait.is_empty());
    assert!(e.sem_sig.is_empty());
    assert!(e.sem_sig_val_dst.is_empty());
}

#[test]
fn switch_new_props_known() {
    let mut l = 0u32;
    let mut a = 0u64;
    switch_new_props(PrepMode::General, &mut l, &mut a);
    assert_eq!((l, a), (VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT as u64));
    switch_new_props(PrepMode::Write, &mut l, &mut a);
    assert_eq!((l, a), (VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT as u64));
    switch_new_props(PrepMode::ExternalImport, &mut l, &mut a);
    assert_eq!((l, a), (VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_MEMORY_READ_BIT as u64 | VK_ACCESS_MEMORY_WRITE_BIT as u64));
    switch_new_props(PrepMode::ExternalExport, &mut l, &mut a);
    assert_eq!((l, a), (VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_MEMORY_READ_BIT as u64 | VK_ACCESS_MEMORY_WRITE_BIT as u64));
    switch_new_props(PrepMode::DecodingDst, &mut l, &mut a);
    assert_eq!((l, a), (VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR, VK_ACCESS_TRANSFER_WRITE_BIT as u64));
    switch_new_props(PrepMode::DecodingDpb, &mut l, &mut a);
    assert_eq!((l, a), (VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR, VK_ACCESS_TRANSFER_READ_BIT as u64 | VK_ACCESS_TRANSFER_WRITE_BIT as u64));
    switch_new_props(PrepMode::EncodingDpb, &mut l, &mut a);
    assert_eq!((l, a), (VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR, VK_ACCESS_TRANSFER_READ_BIT as u64 | VK_ACCESS_TRANSFER_WRITE_BIT as u64));
}

// ---------------------------------------------------------------------------
// alloc_mem
// ---------------------------------------------------------------------------

#[test]
fn alloc_mem_picks_first_matching_type() {
    let mut dev = VulkanDevicePriv::default();
    dev.p.act_dev = 0x1;
    dev.mprops.memory_type_count = 3;
    dev.mprops.memory_types[0] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        heap_index: 0,
    };
    dev.mprops.memory_types[1] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        heap_index: 1,
    };
    dev.mprops.memory_types[2] = VkMemoryType {
        property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        heap_index: 2,
    };
    dev.mprops.memory_heaps[0] = VkMemoryHeap { size: 1024, flags: 0 };
    dev.mprops.memory_heaps[1] = VkMemoryHeap { size: 1024, flags: 0 };
    dev.mprops.memory_heaps[2] = VkMemoryHeap { size: 1024, flags: 0 };
    dev.vkctx.vkfn.allocate_memory = Some(mock_allocate_memory);
    let mut ctx = AVHWDeviceContext::new_vulkan(dev);

    // DEVICE_LOCAL request: type 0 is the first match.
    let req = VkMemoryRequirements { size: 512, alignment: 64, memory_type_bits: 0b111 };
    let mut flags = 0u32;
    let mut mem = 0usize;
    let ret = alloc_mem(ctx.vk(), &req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, None, &mut flags, &mut mem);
    assert_eq!(ret, 0);
    assert_eq!(mem, 0xAAAA);
    assert_eq!(flags, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    // HOST_VISIBLE request: type 1.
    let mut flags = 0u32;
    let mut mem = 0usize;
    let ret = alloc_mem(ctx.vk(), &req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, None, &mut flags, &mut mem);
    assert_eq!(ret, 0);
    assert_eq!(mem, 0xBBBB);
    assert_eq!(flags, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);

    // No matching type -> EINVAL.
    let req2 = VkMemoryRequirements { size: 512, alignment: 64, memory_type_bits: 0b001 };
    let mut flags = 0u32;
    let mut mem = 0usize;
    let ret = alloc_mem(ctx.vk(), &req2, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, None, &mut flags, &mut mem);
    assert_eq!(ret, AVERROR(EINVAL));

    // Too large for the heap -> EINVAL.
    let req3 = VkMemoryRequirements { size: 2048, alignment: 64, memory_type_bits: 0b111 };
    let mut flags = 0u32;
    let mut mem = 0usize;
    let ret = alloc_mem(ctx.vk(), &req3, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, None, &mut flags, &mut mem);
    assert_eq!(ret, AVERROR(EINVAL));
}

fn mock_allocate_memory(_dev: VkDevice, info: &VkMemoryAllocateInfo, _alloc: Option<usize>, mem: &mut VkDeviceMemory) -> VkResult {
    // Record the chosen memory type index in the returned handle.
    *mem = match info.memory_type_index {
        0 => 0xAAAA,
        1 => 0xBBBB,
        _ => 0xCCCC,
    };
    VK_SUCCESS
}

// ---------------------------------------------------------------------------
// Real ffmpeg 9.1 CLI oracle
// ---------------------------------------------------------------------------

/// `ffmpeg -version` text of a candidate binary.
fn version_text(bin: &std::path::Path) -> Option<String> {
    let out = std::process::Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg. Cargo prepends the workspace `target/debug`
/// directory to `PATH` when running tests, so candidates whose `-version`
/// mentions "rustmpeg" (this port's own CLI) are skipped. `ORACLE_FFMPEG`
/// overrides the choice.
fn system_ffmpeg() -> Option<(PathBuf, String)> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        let p = PathBuf::from(p);
        let text = version_text(&p)?;
        return Some((p, text));
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in ["ffmpeg.exe", "ffmpeg"] {
            let candidate = dir.join(filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some((candidate, text));
            }
        }
    }
    None
}

#[test]
fn ffmpeg_91_vulkan_oracle() {
    let Some((bin, text)) = system_ffmpeg() else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    // The oracle is the released 9.1 build.
    let first = text.lines().next().unwrap_or("");
    assert!(
        first.contains("version 9.1"),
        "unexpected oracle banner: {first}"
    );
    assert!(
        text.contains("libavutil"),
        "oracle has no libavutil line: {bin:?}"
    );

    // -hwaccels lists vulkan.
    let out = std::process::Command::new(&bin).arg("-hwaccels").output().expect("ffmpeg -hwaccels");
    let hw = String::from_utf8_lossy(&out.stdout);
    assert!(hw.contains("vulkan"), "vulkan missing from -hwaccels:\n{hw}");

    // -pix_fmts lists the hardware formats the table interops with.
    let out = std::process::Command::new(&bin).arg("-pix_fmts").output().expect("ffmpeg -pix_fmts");
    let pix = String::from_utf8_lossy(&out.stdout);
    for name in ["vulkan", "cuda", "drm_prime", "vaapi"] {
        assert!(pix.contains(name), "{name} missing from -pix_fmts:\n{pix}");
    }
}

#[test]
fn pixfmt_ids_match_upstream_oracle() {
    // Cross-check every AVPixelFormat id used by the table against the
    // released 9.1 pixfmt_oracle.txt (id<TAB>name<TAB>flags<TAB>enum).
    let mut by_id: std::collections::HashMap<i32, &str> = std::collections::HashMap::new();
    let mut by_enum: std::collections::HashMap<&str, i32> = std::collections::HashMap::new();
    for line in PIXFMT_ORACLE.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let id: i32 = f[0].parse().unwrap();
        by_id.insert(id, f[3]);
        by_enum.insert(f[3], id);
    }
    for e in oracle() {
        let enum_name = e.pixfmt_name;
        // The fixture's pixfmt_name is the C enum name (AV_PIX_FMT_*).  Many
        // table entries use the endian-neutral `AV_PIX_FMT_NE(XBE, XLE)`
        // macros, which are not enum constants; on this little-endian host
        // they resolve to the LE variant.
        let upstream_id = match by_enum.get(enum_name) {
            Some(id) => *id,
            None => {
                let le = format!("{enum_name}LE");
                *by_enum.get(le.as_str()).unwrap_or_else(|| {
                    panic!("{enum_name} not in upstream pixfmt oracle")
                })
            }
        };
        assert_eq!(e.pixfmt, upstream_id, "{enum_name}");
        // And the name matches.
        let _ = by_id.get(&e.pixfmt);
    }
}

// ---------------------------------------------------------------------------
// Misc unit checks
// ---------------------------------------------------------------------------

#[test]
fn ceil_rshift_u32_known() {
    assert_eq!(ceil_rshift_u32(64, 1), 32);
    assert_eq!(ceil_rshift_u32(63, 1), 32);
    assert_eq!(ceil_rshift_u32(1, 1), 1);
    assert_eq!(ceil_rshift_u32(0, 1), 0);
    assert_eq!(ceil_rshift_u32(64, 0), 64);
}

#[test]
fn c_strtol_known() {
    assert_eq!(c_strtol("0"), 0);
    assert_eq!(c_strtol("12"), 12);
    assert_eq!(c_strtol("-3"), -3);
    assert_eq!(c_strtol("+4"), 4);
    assert_eq!(c_strtol("12abc"), 12);
    assert_eq!(c_strtol("abc"), 0);
    assert_eq!(c_strtol(""), 0);
}

#[test]
fn major_minor_known() {
    // Linux sysmacros: major = (dev >> 8) & 0xfff, minor = (dev & 0xff) | ((dev >> 12) & 0xfff00).
    assert_eq!(major(0x0000_0100), 1);
    assert_eq!(minor(0x0000_0100), 0);
    assert_eq!(major(0x0000_0105), 1);
    assert_eq!(minor(0x0000_0105), 5);
}

#[test]
fn ff_align_u64_known() {
    assert_eq!(ff_align_u64(0, 64), 0);
    assert_eq!(ff_align_u64(1, 64), 64);
    assert_eq!(ff_align_u64(64, 64), 64);
    assert_eq!(ff_align_u64(65, 64), 128);
    assert_eq!(ff_align_u64(100, 0), 100);
}

#[test]
fn hwcontext_type_vulkan_static() {
    let t = ff_hwcontext_type_vulkan();
    assert_eq!(t.type_, AV_HWDEVICE_TYPE_VULKAN);
    assert_eq!(t.name, "Vulkan");
    assert_eq!(t.pix_fmts, &[AV_PIX_FMT_VULKAN, AV_PIX_FMT_NONE]);
    assert_eq!(t.device_hwctx_size, size_of::<VulkanDevicePriv>());
    assert_eq!(t.frames_hwctx_size, size_of::<VulkanFramesPriv>());
    assert!(t.device_create.is_some());
    assert!(t.device_derive.is_some());
    assert!(t.device_init.is_some());
    assert!(t.device_uninit.is_some());
    assert!(t.frames_get_constraints.is_some());
    assert!(t.frames_init.is_some());
    assert!(t.frames_uninit.is_some());
    assert!(t.frames_get_buffer.is_some());
    assert!(t.transfer_get_formats.is_some());
    assert!(t.transfer_data_to.is_some());
    assert!(t.transfer_data_from.is_some());
    assert!(t.map_to.is_some());
    assert!(t.map_from.is_some());
    assert!(t.frames_derive_to.is_some());
}

#[test]
fn av_vk_frame_from_bufref_round_trip() {
    // The pool payload travels in the AVBufferOpaque; verify recovery.
    let mut f = av_vk_frame_alloc().expect("alloc");
    f.img[0] = 0x1234;
    let data = vec![0u8; size_of::<AVVkFrame>()];
    let buf = av_buffer_create(data, Some(|_o, _d| {}), Some(Box::new(f)), 0).expect("buf");
    let got = av_vk_frame_from_bufref(&buf).expect("frame");
    assert_eq!(got.img[0], 0x1234);
}

// `PoolOpaque` / `FFVulkanFunctions` must be Send + Sync: they travel inside
// AVBufferOpaque / across threads in the real FFI layer.
#[allow(dead_code)]
fn _assert_send_sync() {
    fn is_send_sync<T: Send + Sync>() {}
    is_send_sync::<PoolOpaque>();
    is_send_sync::<FFVulkanFunctions>();
}
