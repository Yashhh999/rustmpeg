//! `libavfilter/vsrc_testsrc_vulkan.c` (FFmpeg release/9.1) — the
//! `color_vulkan` video source, a literal clean-room port.
//!
//! The filter generates a constant-colour video stream on a Vulkan compute
//! queue: a single `color.comp` compute shader (`libavfilter/vulkan/
//! color.comp.glsl`) writes a `mat4 color_data` push constant into the
//! output image, one matrix column (RGBA float4) per plane.  This module
//! ports the **CPU side** of the filter bit-exactly:
//!
//! * [`init_filter`] — the one-time Vulkan pipeline setup plus the
//!   RGB→YUV push-constant computation ([`TestSrcVulkanPushData`]).
//! * [`testsrc_vulkan_config_props`] — output format resolution, time base,
//!   link property propagation.
//! * [`testsrc_vulkan_activate`] — the frame production state machine
//!   (duration/EOF, `draw_once` picture caching, frame metadata).
//! * [`testsrc_vulkan_uninit`] — teardown.
//! * [`color_vulkan_options`] / [`color_vulkan_class`] /
//!   [`ff_vsrc_color_vulkan`] — the `AVOption` table / `AVClass` /
//!   `FFFilter` descriptor (metadata parity, C `offsetof` values).
//! * [`ff_vk_set_perm`] — the component permutation LUT from
//!   `libavutil/vulkan.c` (verbatim, pure CPU).
//! * [`av_pix_fmt_count_planes`] / [`av_get_pix_fmt`] / [`av_inv_q`] —
//!   local literal ports of the libavutil helpers this file calls (see
//!   below for why they are local).
//!
//! # Vulkan device boundary (documented adaptation)
//!
//! The reference FFmpeg 9.1 build tree (`/home/vscode/ffmpeg9`, git
//! `08fe207`) is configured `CONFIG_VULKAN=0` — no Vulkan device, no
//! Vulkan headers, and `libavfilter/vulkan_filter.c` / `libavutil/vulkan.c`
//! are not compiled.  The live `/usr/local/bin/ffmpeg` 9.1 likewise has no
//! `*_vulkan` filters.  The GPU work is therefore **not observable on the
//! CPU** and cannot be a differential oracle.
//!
//! This port models the Vulkan boundary with the same struct names/fields
//! as `libavutil/vulkan.h` + `libavfilter/vulkan_filter.h` (the subset this
//! file touches) and **recording stubs** for every `ff_vk_*` call:
//!
//! * [`FFVulkanContext`], [`FFVkExecPool`], [`FFVulkanShader`],
//!   [`FFVulkanDescriptorSet`], [`FFVulkanDescriptorSetBinding`],
//!   [`AVVulkanDeviceQueueFamily`] mirror the C struct field names (driver
//!   state omitted — there is no device).
//! * Every `ff_vk_*` function performs the CPU-side struct bookkeeping the
//!   real function performs (pipeline layout, push-constant ranges,
//!   descriptor-set bindings, `frames_ref`) and appends a [`VkLogRec`] to a
//!   thread-local call log ([`vk_log_reset`] / [`vk_log_dump`]).  The log
//!   records the exact arguments, including the 64-byte push-constant
//!   payload handed to [`ff_vk_filter_process_simple`] — so the oracle can
//!   verify the float bits the shader would receive.
//! * `ff_vk_qf_find` synthesizes the deterministic compute queue family
//!   (`idx 0, num 1, flags = the requested mask`) a compute-capable device
//!   would yield; the real function searches the device's queue families.
//! * `ff_vk_filter_init_context` stores a dummy 1-byte [`AVBufferRef`] in
//!   `frames_ref` (the real one builds a Vulkan frames context) so the
//!   `av_buffer_ref()` in `config_props` succeeds.
//! * `ff_color_comp_spv_data` / `ff_color_comp_spv_len` are build-generated
//!   from `color.comp.glsl` (glslangValidator + `tools/spv2h`) and absent
//!   from the `CONFIG_VULKAN=0` tree; a fixed placeholder blob is used and
//!   only its length is observable (passed to the recording
//!   `ff_vk_shader_link`).
//!
//! # Local libavutil helpers (documented adaptations)
//!
//! * [`av_pix_fmt_count_planes`] is the **literal** `libavutil/pixdesc.c`
//!   component-based port (`planes[comp[i].plane] = 1` over
//!   `nb_components`).  The workspace `rustmpeg-util::imgutils` port counts
//!   via `max_step[p] > 0` and special-cases palette formats to 2 planes;
//!   the two differ for e.g. `pal8` (component-based: 1, `max_step`-based:
//!   2), which is observable through the descriptor-set binding count.  The
//!   literal version is used for bit-exactness.
//! * [`av_get_pix_fmt`] ports `libavutil/pixdesc.c`'s name lookup including
//!   the `rgb32`→`argb` / `bgr32`→`abgr` aliases and the `le`/`be` suffix
//!   fallback (little-endian host).  `av_match_name()` alias matching is not
//!   ported: the workspace descriptor table carries no alias column.  The
//!   oracle only exercises exact-name lookups.
//! * [`av_inv_q`] is the `rational.h` static inline (`{ q.den, q.num }`).
//! * `AVCOL_RANGE_*`, `AV_FRAME_FLAG_KEY`, `AV_PIX_FMT_VULKAN`, `ENOTSUP`
//!   are defined here (the workspace util does not export them);
//!   `AV_PICTURE_TYPE_I` is `rustmpeg_util::frame::picture_type::I` and
//!   `FFERROR_NOT_READY` is `crate::avfilter::FFERROR_NOT_READY`.
//!
//! # Private-data model (documented adaptation)
//!
//! Upstream keeps the whole `TestSrcVulkanContext` in one `av_mallocz`'d
//! private struct addressed by `AVOption.offset` (C `offsetof`).  The
//! crate's `crate::avfilter` models `priv_` as `Box<dyn Any>`; this port
//! stores a plain [`TestSrcVulkanContext`] there (same trick as
//! `f_segment.rs`).  Consequences:
//!
//! * The `AVOption` table / `AVClass` are built with the **C `offsetof`
//!   values** (dumped by the oracle harness: `color_rgba` 2520, `w` 2588,
//!   `out_format_string` 2608, `out_range` 2616, `frame_rate` 2632,
//!   `duration` 2648, `sar` 2656, `priv_size` 2680) so the metadata is
//!   byte-identical to upstream.
//! * [`color_vulkan_context`] is the canonical constructor: it runs
//!   `ff_filter_alloc` (which applies the option defaults to a transient
//!   [`OptObject`] of the C private size at the C offsets), reads the
//!   defaults back into the plain struct, then installs it as `priv_`.
//! * [`color_vulkan_init_str`] mirrors `avfilter_init_str`: it parses the
//!   `key=val:key=val` chain with the crate's `ff_filter_opt_parse`,
//!   applies it with the real `av_opt_set_defaults` + `av_opt_set_dict2`
//!   machinery on a fresh `OptObject` (C private size / C offsets), reads
//!   the fields back into the struct, runs the filter's `init` callback,
//!   sets `AV_CLASS_STATE_INITIALIZED`, and reports unknown options with
//!   `AVERROR_OPTION_NOT_FOUND` — the same order as upstream.  Generic
//!   filter options (`threads`, `enable`, ...) are not applied (documented
//!   limit, same as `f_segment.rs`).
//!
//! # Bit-exact integer / floating point math
//!
//! * The RGB→YUV computation is transcribed in the exact C source order:
//!   `rgbad[i] = color_rgba[i] / 255.0` (f64), `ff_matrix_mul_3x3_vec`
//!   (the crate's bit-exact `colorspace` port, no FMA contraction), the
//!   MPEG-range scaling `yuvad[i] *= (chroma ? 224.0 : 219.0) / 255.0;
//!   yuvad[i] += (chroma ? 128.0 : 16.0) / 255.0`, the full-range chroma
//!   `+= 0.5`, the gray alpha placement `yuvad[1] = yuvad[3]` for
//!   `nb_components <= 2`, and the final `double`→`float` narrowing.
//! * `off = comp.offset / (FFALIGN(comp.depth, 8) / 8)` is integer
//!   division of the byte offset by the aligned bytes-per-sample (depth 1
//!   → 1, depth 8 → 1, depth 9..16 → 2).  `fmt_lut[c_off++]` walks the
//!   components in plane order; `color_comp[fmt_lut[c_off]]` selects the
//!   RGBA channel.
//! * `sizeof(TestSrcVulkanPushData)` is 64 bytes (4×4 `float`, no padding);
//!   [`TestSrcVulkanPushData::as_bytes`] renders the native-endian (LE on
//!   x86-64) float bits exactly as the C `memcpy` would.
//! * `av_rescale_q(s->pts, s->time_base, AV_TIME_BASE_Q)` uses the crate's
//!   bit-exact rescaler; `AV_TIME_BASE_Q = {1, 1000000}`.
//! * `s->pts++` / `s->nb_frame++` are wrapping (`unsigned int`).
//!
//! # Traps
//!
//! * **`draw_once`**: the only public mode (`TESTSRC_COLOR`) sets
//!   `draw_once = 1`, so the picture is rendered once into `picref` and
//!   every subsequent frame is an `av_frame_clone` of it (the
//!   `ff_vk_filter_process_simple` call happens exactly once).  The
//!   `draw_once = 0` branch (fresh render per frame) is only reachable by
//!   overriding the field after init.
//! * **`draw_once_reset`**: frees `picref` and re-renders on the next
//!   activate (used by `config_props` reconfiguration upstream).
//! * **Duration EOF**: `av_rescale_q(pts, time_base, AV_TIME_BASE_Q) >=
//!   duration` with `duration >= 0` sets `AVERROR_EOF` at `pts` and
//!   returns 0 (no frame).  `duration = -1` (the default, applied by
//!   `av_opt_set_defaults`) never EOFs; the *string* `"duration=-1"` is
//!   rejected by the `AV_OPT_TYPE_DURATION` range check (`ERANGE`).
//! * **`FFERROR_NOT_READY`** when `ff_outlink_frame_wanted()` is 0 (the
//!   scheduler clears `frame_wanted_out` after each pushed frame).
//! * **`av_pix_fmt_count_planes`** component-based counting (see above) —
//!   `pal8` has 1 plane, not 2.
//! * **`ff_vk_set_perm`** special cases: GBRP/GBRAP/GBRP10/12/14/16/
//!   GBRPF16/F32/GBRAP10/12/14/16/F16/F32 → `[1,2,0,3]`; X2BGR10 →
//!   `[0,2,1,3]`; BGRA/BGR0 → `[2,1,0,3]`; everything else (incl.
//!   X2RGB10, BGR24, RGB24) → `[0,1,2,3]`.  `inv` inverts the LUT.
//! * **`nb_components <= 2`** (gray/ya): `yuvad[1] = yuvad[3]` places the
//!   alpha in the second channel slot (only observable for `ya8`, where
//!   component 1 is alpha).
//! * **RGB formats** skip the YUV matrix entirely (`csp = AVCOL_SPC_RGB`,
//!   `yuvad = rgbad`); the range scaling is also skipped.
//! * **`av_csp_luma_coeffs_from_avcsp(AVCOL_SPC_SMPTE170M)`** always
//!   succeeds; the `AVERROR(EINVAL)` path is unreachable in practice.
//!
//! # Documented limits
//!
//! * No Vulkan device: the GPU pipeline, SPIR-V link and image stores are
//!   recording stubs (see above).  The pixel *content* is not produced.
//! * `init_filter` with an invalid `output_format` (no descriptor) is
//!   undefined behaviour upstream (NULL deref); the port returns
//!   `AVERROR(EINVAL)` from the colour branch instead.  `config_props`
//!   validates the format string first, so this is unreachable via the
//!   public API.
//! * Out-of-bounds `color_data[i][off]` writes (a descriptor with
//!   `offset / bytes_per_sample >= 4`) are undefined behaviour upstream;
//!   the port bounds-checks and skips.  No real descriptor triggers it.
//! * `av_get_pix_fmt` alias matching (`av_match_name`) is not ported (no
//!   alias column in the workspace descriptor table).
//! * `color=random` / `color=bikeshed` are nondeterministic upstream
//!   (`av_get_random_seed`); the workspace `av_parse_color` returns
//!   `AVERROR(EINVAL)` for them.  The oracle does not exercise them.
//! * Generic filter options are not applied by `color_vulkan_init_str`.
//! * The graph scheduler / thread pool is not exercised; tests drive
//!   `config_props` / `activate` directly (see
//!   `tests/oracle_filter_vsrc_testsrc_vulkan.rs`).
//!
//! # Oracle
//!
//! `tests/oracle_filter_vsrc_testsrc_vulkan.rs` replays
//! `tests/fixtures/oracle_filter_vsrc_testsrc_vulkan.txt`, the transcript
//! of a gcc-compiled (`-O2 -fwrapv`) C harness that `#include`s the
//! **verbatim** release/9.1 `libavfilter/vsrc_testsrc_vulkan.c`
//! (byte-identical copy in `tests/oracle_filter_vsrc_testsrc_vulkan/`,
//! md5 `5e473f38d95b98f234118b21c930c0cb`) against the static FFmpeg 9.1
//! build at `/home/vscode/ffmpeg9` (`--disable-asm --enable-static
//! --disable-shared`, git `08fe207`, `CONFIG_VULKAN=0`).  The harness
//! provides the stub `vulkan_filter.h` (Vulkan type subset) and the
//! recording `ff_vk_*` stubs, and drives the metadata, `ff_vk_set_perm`,
//! option parsing + `config_props`, `init_filter` over a 40-format colour
//! matrix, the `activate` state machine and `uninit`.  The full transcript
//! must match byte-for-byte.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::missing_panics_doc,
    clippy::mutable_key_type,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::unnecessary_wraps
)]

use std::cell::{Ref, RefCell, RefMut};
use std::fmt::Write as _;
use std::sync::Arc;

use rustmpeg_util::buffer::{av_buffer_alloc, av_buffer_ref, av_buffer_unref, AVBufferRef};
use rustmpeg_util::csp::{
    av_csp_luma_coeffs_from_avcsp, AVCOL_SPC_RGB, AVCOL_SPC_SMPTE170M, AVLumaCoefficients,
};
use rustmpeg_util::error::{averror, AVERROR_EOF, AVERROR_OPTION_NOT_FOUND};
use rustmpeg_util::frame::{
    av_frame_clone, av_frame_free, picture_type, AVFrame,
};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::mem::{EINVAL, ENOMEM};
use rustmpeg_util::opt::{
    av_dict_iterate, av_opt_get, av_opt_set_defaults, av_opt_set_dict2, AVDictionary, AVClass,
    AVOption, AVOptionType, OptDefaultValue, OptObject, AV_OPT_ALLOW_NULL,
    AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_VIDEO_PARAM, AV_OPT_SEARCH_CHILDREN,
};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_FLAG_RGB, AV_PIX_FMT_NONE, AV_PIX_FMT_NB, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::utils::av_get_time_base_q;
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

use crate::avfilter::{
    ff_avfilter_link_set_in_status, ff_filter_alloc, ff_filter_frame, ff_filter_opt_parse,
    ff_get_video_buffer, ff_outlink_frame_wanted, AVFilter, AVFilterPad, AVFILTER_FLAG_HWDEVICE,
    AVMEDIA_TYPE_VIDEO, FFERROR_NOT_READY, FF_FILTER_FLAG_HWFRAME_AWARE, FilterContextRef,
    FilterLinkRef,
};
use crate::colorspace::{ff_fill_rgb2yuv_table, ff_matrix_mul_3x3_vec};

// ============================================================ constants

/// `AV_PIX_FMT_VULKAN` (libavutil/pixfmt.h).
pub const AV_PIX_FMT_VULKAN: i32 = 190;
/// `AVCOL_RANGE_UNSPECIFIED` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
/// `AVCOL_RANGE_MPEG` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AVCOL_RANGE_JPEG` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_JPEG: i32 = 2;
/// `AV_FRAME_FLAG_KEY` (libavutil/frame.h): `(1 << 1)`.
pub const AV_FRAME_FLAG_KEY: i32 = 1 << 1;
/// `ENOTSUP` (Linux errno).
pub const ENOTSUP: i32 = 95;
/// `AV_CLASS_STATE_INITIALIZED` (libavutil/opt.h).
pub const AV_CLASS_STATE_INITIALIZED: u32 = 1 << 0;

/// `VK_NULL_HANDLE`.
pub const VK_NULL_HANDLE: u64 = 0;
/// `VK_QUEUE_COMPUTE_BIT`.
pub const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
/// `VK_SHADER_STAGE_COMPUTE_BIT`.
pub const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
/// `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`.
pub const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: i32 = 3;
/// `FF_VK_DEFAULT_EXEC_CONTEXTS` (libavutil/vulkan.h).
pub const FF_VK_DEFAULT_EXEC_CONTEXTS: i32 = 4;
/// `FF_VK_MAX_DESCRIPTOR_SETS`.
pub const FF_VK_MAX_DESCRIPTOR_SETS: usize = 4;
/// `FF_VK_MAX_DESCRIPTOR_BINDINGS`.
pub const FF_VK_MAX_DESCRIPTOR_BINDINGS: usize = 16;
/// `FF_VK_MAX_DESCRIPTOR_TYPES`.
pub const FF_VK_MAX_DESCRIPTOR_TYPES: usize = 16;
/// `FF_VK_MAX_PUSH_CONSTS`.
pub const FF_VK_MAX_PUSH_CONSTS: usize = 4;

// ===================================================== Vulkan type subset
// Mirrors of the libavutil/vulkan.h + libavfilter/vulkan_filter.h subset
// used by vsrc_testsrc_vulkan.c (driver state omitted; see module docs).

/// `VkPushConstantRange`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPushConstantRange {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

/// `VkSpecializationInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkSpecializationInfo {
    pub map_entry_count: u32,
    pub p_map_entries: Option<usize>,
    pub p_data: Option<usize>,
}

/// `VkDescriptorSetLayoutBinding`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: i32,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub p_immutable_samplers: Option<usize>,
}

/// `VkDescriptorPoolSize`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkDescriptorPoolSize {
    pub type_: i32,
    pub descriptor_count: u32,
}

/// `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    pub s_type: i32,
    pub p_next: Option<usize>,
    pub required_subgroup_size: u32,
}

/// `FFVulkanDescriptorSetBinding` (libavutil/vulkan.h).
#[derive(Debug, Clone, Default)]
pub struct FFVulkanDescriptorSetBinding {
    pub name: Option<&'static str>,
    pub type_: i32,
    pub mem_layout: Option<&'static str>,
    pub mem_quali: Option<&'static str>,
    pub buf_content: Option<&'static str>,
    pub dimensions: u32,
    pub elems: u32,
    pub stages: u32,
    pub buf_elems: u32,
    pub samplers: [u64; 4],
}

/// `FFVulkanDescriptorSet` (libavutil/vulkan.h).
#[derive(Debug, Clone, Default)]
pub struct FFVulkanDescriptorSet {
    pub binding: [VkDescriptorSetLayoutBinding; FF_VK_MAX_DESCRIPTOR_BINDINGS],
    pub binding_offset: [u64; FF_VK_MAX_DESCRIPTOR_BINDINGS],
    pub nb_bindings: i32,
    pub singular: i32,
}

/// `FFVulkanShader` (libavutil/vulkan.h).
#[derive(Debug, Default)]
pub struct FFVulkanShader {
    pub name: Option<&'static str>,
    pub precompiled: i32,
    pub specialization_info: Option<usize>,
    pub lg_size: [u32; 3],
    pub stage: u32,
    pub bind_point: i32,
    pub subgroup_info: VkPipelineShaderStageRequiredSubgroupSizeCreateInfo,
    pub pipeline: u64,
    pub pipeline_layout: u64,
    pub push_consts: [VkPushConstantRange; FF_VK_MAX_PUSH_CONSTS],
    pub push_consts_num: i32,
    pub desc_set: [FFVulkanDescriptorSet; FF_VK_MAX_DESCRIPTOR_SETS],
    pub nb_descriptor_sets: i32,
    pub desc_layout: [u64; FF_VK_MAX_DESCRIPTOR_SETS],
    pub use_push: i32,
    pub desc_pool_size: [VkDescriptorPoolSize; FF_VK_MAX_DESCRIPTOR_TYPES],
    pub nb_desc_pool_size: i32,
}

/// `FFVkExecPool` (libavutil/vulkan.h).
#[derive(Debug, Default)]
pub struct FFVkExecPool {
    pub contexts: Option<usize>,
    pub idx: u64,
    pub cmd_buf_pools: Option<usize>,
    pub cmd_bufs: Option<usize>,
    pub pool_size: i32,
    pub reg_shd: Option<usize>,
    pub nb_reg_shd: i32,
}

/// `AVVulkanDeviceQueueFamily` (libavutil/hwcontext_vulkan.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVVulkanDeviceQueueFamily {
    pub idx: i32,
    pub num: i32,
    pub flags: u32,
    pub video_caps: u32,
}

/// `FFVulkanContext` (libavutil/vulkan.h) — the subset this file touches.
///
/// `class` is the first member: upstream `ff_filter_alloc` writes the
/// filter's `AVClass` pointer into the first bytes of the private struct
/// (`*(const AVClass**)ret->priv = filter->priv_class`), which lands in
/// `vkctx.class`.
#[derive(Debug, Default)]
pub struct FFVulkanContext {
    pub class: Option<AVClass>,
    pub log_parent: Option<usize>,
    pub input_frames_ref: Option<AVBufferRef>,
    pub frames_ref: Option<AVBufferRef>,
    pub output_width: i32,
    pub output_height: i32,
    pub output_format: i32,
}

// ============================================================ call log

/// Recording-stub call kinds (mirror the C harness `VkLogKind`).
pub const VKLOG_QF_FIND: i32 = 0;
/// Recording-stub call kinds.
pub const VKLOG_EXEC_POOL_INIT: i32 = 1;
/// Recording-stub call kinds.
pub const VKLOG_EXEC_POOL_FREE: i32 = 2;
/// Recording-stub call kinds.
pub const VKLOG_SHADER_LOAD: i32 = 3;
/// Recording-stub call kinds.
pub const VKLOG_SHADER_ADD_PUSH_CONST: i32 = 4;
/// Recording-stub call kinds.
pub const VKLOG_SHADER_ADD_DESC_SET: i32 = 5;
/// Recording-stub call kinds.
pub const VKLOG_SHADER_LINK: i32 = 6;
/// Recording-stub call kinds.
pub const VKLOG_SHADER_REGISTER_EXEC: i32 = 7;
/// Recording-stub call kinds.
pub const VKLOG_SHADER_FREE: i32 = 8;
/// Recording-stub call kinds.
pub const VKLOG_FILTER_INIT_CONTEXT: i32 = 9;
/// Recording-stub call kinds.
pub const VKLOG_FILTER_PROCESS_SIMPLE: i32 = 10;
/// Recording-stub call kinds.
pub const VKLOG_UNINIT: i32 = 11;

/// Maximum recorded calls (the C harness uses 8192).
pub const VKLOG_MAX: usize = 8192;

/// One recorded Vulkan-boundary call (mirror of the C harness `VkLogRec`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkLogRec {
    pub kind: i32,
    pub a: i32,
    pub b: i32,
    pub c: i32,
    pub d: i32,
    pub u: u32,
    pub u64: u64,
    pub lg: [u32; 3],
    pub push: Vec<u8>,
}

thread_local! {
    static VK_LOG: RefCell<Vec<VkLogRec>> = const { RefCell::new(Vec::new()) };
}

fn with_log<F: FnOnce(&mut Vec<VkLogRec>)>(f: F) {
    VK_LOG.with(|l| f(&mut l.borrow_mut()));
}

/// Reset the thread-local Vulkan call log.
pub fn vk_log_reset() {
    with_log(|log| log.clear());
}

/// Append the thread-local Vulkan call log to `out` in the C harness wire
/// format (see module docs / the oracle test).
pub fn vk_log_dump(out: &mut String, tag: &str) {
    VK_LOG.with(|l| {
        let log = l.borrow();
        let _ = writeln!(out, "{tag}.log.n={}", log.len());
        for (i, r) in log.iter().enumerate() {
            let _ = writeln!(
                out,
                "{tag}.log[{i}].kind={} a={} b={} c={} d={} u={} u64={} lg={},{},{}",
                r.kind, r.a, r.b, r.c, r.d, r.u, r.u64, r.lg[0], r.lg[1], r.lg[2]
            );
            if !r.push.is_empty() {
                let _ = write!(out, "{tag}.log[{i}].push=");
                for b in &r.push {
                    let _ = write!(out, "{b:02x}");
                }
                out.push('\n');
            }
        }
    });
}

// ================================================= SPIR-V placeholder blob

/// `ff_color_comp_spv_data` — placeholder for the build-generated SPIR-V
/// (see module docs).  Only the length is observable.
pub const FF_COLOR_COMP_SPV_DATA: &[u8] = &[0x03, 0x02, 0x23, 0x07];
/// `ff_color_comp_spv_len`.
pub const FF_COLOR_COMP_SPV_LEN: u32 = FF_COLOR_COMP_SPV_DATA.len() as u32;

// ================================================= ff_vk_* recording stubs

/// `ff_vk_qf_find` (libavutil/vulkan.c) — recording stub.  Synthesizes the
/// deterministic compute queue family (`idx 0, num 1`).
pub fn ff_vk_qf_find(
    _s: &FFVulkanContext,
    flags: u32,
    idx: i32,
) -> Option<AVVulkanDeviceQueueFamily> {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_QF_FIND,
                ..Default::default()
            };
            r.a = flags as i32;
            r.b = idx;
            log.push(r);
        }
    });
    Some(AVVulkanDeviceQueueFamily {
        idx: 0,
        num: 1,
        flags,
        video_caps: 0,
    })
}

/// `ff_vk_exec_pool_init` (libavutil/vulkan.c) — recording stub.
#[allow(clippy::too_many_arguments)]
pub fn ff_vk_exec_pool_init(
    _s: &FFVulkanContext,
    _qf: &AVVulkanDeviceQueueFamily,
    pool: &mut FFVkExecPool,
    nb_contexts: i32,
    _nb_queries: i32,
    _query_type: u32,
    _query_64bit: i32,
    _query_create_pnext: Option<usize>,
) -> i32 {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_EXEC_POOL_INIT,
                ..Default::default()
            };
            r.a = nb_contexts;
            log.push(r);
        }
    });
    pool.idx = 0;
    pool.pool_size = nb_contexts;
    pool.nb_reg_shd = 0;
    0
}

/// `ff_vk_exec_pool_free` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_exec_pool_free(_s: &FFVulkanContext, pool: &mut FFVkExecPool) {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            log.push(VkLogRec {
                kind: VKLOG_EXEC_POOL_FREE,
                ..Default::default()
            });
        }
    });
    pool.pool_size = 0;
    pool.nb_reg_shd = 0;
}

/// `ff_vk_shader_load` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_shader_load(
    shd: &mut FFVulkanShader,
    stage: u32,
    name: Option<&'static str>,
    lg_size: [u32; 3],
    precompiled: i32,
) -> i32 {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_SHADER_LOAD,
                ..Default::default()
            };
            r.a = stage as i32;
            r.u = precompiled as u32;
            r.lg = lg_size;
            log.push(r);
        }
    });
    shd.stage = stage;
    shd.name = name;
    shd.precompiled = precompiled;
    shd.lg_size = lg_size;
    0
}

/// `ff_vk_shader_add_push_const` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_shader_add_push_const(
    shd: &mut FFVulkanShader,
    offset: i32,
    size: i32,
    stages: u32,
) -> i32 {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_SHADER_ADD_PUSH_CONST,
                ..Default::default()
            };
            r.a = offset;
            r.b = size;
            r.u = stages;
            log.push(r);
        }
    });
    if shd.push_consts_num < FF_VK_MAX_PUSH_CONSTS as i32 && shd.push_consts_num >= 0 {
        let n = shd.push_consts_num as usize;
        shd.push_consts[n] = VkPushConstantRange {
            stage_flags: stages,
            offset: offset as u32,
            size: size as u32,
        };
        shd.push_consts_num += 1;
    }
    0
}

/// `ff_vk_shader_add_descriptor_set` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_shader_add_descriptor_set(
    _s: &FFVulkanContext,
    shd: &mut FFVulkanShader,
    desc: &[FFVulkanDescriptorSetBinding],
    nb: i32,
    set: i32,
) {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_SHADER_ADD_DESC_SET,
                ..Default::default()
            };
            r.a = nb;
            r.b = set;
            if let Some(d) = desc.first() {
                r.c = d.type_;
                r.d = d.stages as i32;
                r.u = d.elems;
            }
            log.push(r);
        }
    });
    if (0..FF_VK_MAX_DESCRIPTOR_SETS as i32).contains(&set) {
        let ds = &mut shd.desc_set[set as usize];
        for (i, d) in desc.iter().enumerate() {
            if i >= FF_VK_MAX_DESCRIPTOR_BINDINGS || i >= nb.max(0) as usize {
                break;
            }
            ds.binding[i] = VkDescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: d.type_,
                descriptor_count: d.elems,
                stage_flags: d.stages,
                p_immutable_samplers: None,
            };
            ds.binding_offset[i] = 0;
        }
        ds.nb_bindings = nb;
        ds.singular = 1;
        if set >= shd.nb_descriptor_sets {
            shd.nb_descriptor_sets = set + 1;
        }
    }
}

/// `ff_vk_shader_link` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_shader_link(
    _s: &FFVulkanContext,
    _shd: &mut FFVulkanShader,
    _spv_data: &[u8],
    spv_len: u32,
    _entry_point: &str,
) -> i32 {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_SHADER_LINK,
                ..Default::default()
            };
            r.u = spv_len;
            log.push(r);
        }
    });
    0
}

/// `ff_vk_shader_register_exec` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_shader_register_exec(
    _s: &FFVulkanContext,
    pool: &mut FFVkExecPool,
    _shd: &mut FFVulkanShader,
) -> i32 {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            log.push(VkLogRec {
                kind: VKLOG_SHADER_REGISTER_EXEC,
                ..Default::default()
            });
        }
    });
    pool.nb_reg_shd = 1;
    0
}

/// `ff_vk_shader_free` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_shader_free(_s: &FFVulkanContext, shd: &mut FFVulkanShader) {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            log.push(VkLogRec {
                kind: VKLOG_SHADER_FREE,
                ..Default::default()
            });
        }
    });
    *shd = FFVulkanShader::default();
}

/// `ff_vk_filter_init_context` (libavfilter/vulkan_filter.c) — recording
/// stub.  Stores a dummy 1-byte buffer in `frames_ref`.
pub fn ff_vk_filter_init_context(
    _avctx: &FilterContextRef,
    s: &mut FFVulkanContext,
    _frames_ref: Option<AVBufferRef>,
    width: i32,
    height: i32,
    sw_format: i32,
) -> i32 {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_FILTER_INIT_CONTEXT,
                ..Default::default()
            };
            r.a = width;
            r.b = height;
            r.c = sw_format;
            log.push(r);
        }
    });
    s.output_width = width;
    s.output_height = height;
    s.output_format = sw_format;
    av_buffer_unref(&mut s.frames_ref);
    // The real function builds a Vulkan frames context; a dummy buffer
    // stands in so the av_buffer_ref() in config_props succeeds.
    s.frames_ref = av_buffer_alloc(1);
    if s.frames_ref.is_none() {
        return averror(ENOMEM);
    }
    0
}

/// `ff_vk_filter_process_simple` (libavfilter/vulkan_filter.c) — recording
/// stub.  Records the exact push-constant payload.
pub fn ff_vk_filter_process_simple(
    _vkctx: &FFVulkanContext,
    _e: &FFVkExecPool,
    _shd: &FFVulkanShader,
    out_f: Option<&AVFrame>,
    in_f: Option<&AVFrame>,
    sampler: u64,
    wgc_z: u32,
    push_src: &[u8],
) -> i32 {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            let mut r = VkLogRec {
                kind: VKLOG_FILTER_PROCESS_SIMPLE,
                ..Default::default()
            };
            r.a = i32::from(out_f.is_some());
            r.b = i32::from(in_f.is_some());
            r.u64 = sampler;
            r.u = wgc_z;
            r.push = push_src.to_vec();
            log.push(r);
        }
    });
    0
}

/// `ff_vk_uninit` (libavutil/vulkan.c) — recording stub.
pub fn ff_vk_uninit(s: &mut FFVulkanContext) {
    with_log(|log| {
        if log.len() < VKLOG_MAX {
            log.push(VkLogRec {
                kind: VKLOG_UNINIT,
                ..Default::default()
            });
        }
    });
    av_buffer_unref(&mut s.frames_ref);
    av_buffer_unref(&mut s.input_frames_ref);
    s.output_width = 0;
    s.output_height = 0;
    s.output_format = AV_PIX_FMT_NONE;
}

/// `ff_vk_filter_init` (libavfilter/vulkan_filter.c) — the `AVFilter.init`
/// callback.  Recording stub (the real one initialises the device context).
pub fn ff_vk_filter_init(_ctx: &FilterContextRef) -> i32 {
    0
}

// ===================================================== ff_vk_set_perm

/// `ff_vk_set_perm` (libavutil/vulkan.c) — verbatim port.  Fills `lut`
/// with the component→RGBA-channel permutation for `pix_fmt`; `inv`
/// inverts it.
pub fn ff_vk_set_perm(pix_fmt: i32, lut: &mut [i32; 4], inv: i32) {
    // Component constants (libavutil/pixfmt.h); only the ones the switch
    // below matches are needed.
    const GBRP: i32 = 71;
    const GBRAP: i32 = 111;
    const GBRAP10: i32 = 163;
    const GBRAP12: i32 = 161;
    const GBRAP14: i32 = 226;
    const GBRAP16: i32 = 113;
    const GBRAPF16: i32 = 246;
    const GBRP10: i32 = 75;
    const GBRP12: i32 = 135;
    const GBRP14: i32 = 137;
    const GBRP16: i32 = 77;
    const GBRPF16: i32 = 244;
    const GBRPF32: i32 = 175;
    const GBRAP32: i32 = 257;
    const GBRAPF32: i32 = 177;
    const X2BGR10: i32 = 195;
    const BGRA: i32 = 28;
    const BGR0: i32 = 121;

    match pix_fmt {
        GBRP | GBRAP | GBRAP10 | GBRAP12 | GBRAP14 | GBRAP16 | GBRAPF16 | GBRP10 | GBRP12
        | GBRP14 | GBRP16 | GBRPF16 | GBRPF32 | GBRAP32 | GBRAPF32 => {
            lut[0] = 1;
            lut[1] = 2;
            lut[2] = 0;
            lut[3] = 3;
        }
        X2BGR10 => {
            lut[0] = 0;
            lut[1] = 2;
            lut[2] = 1;
            lut[3] = 3;
        }
        BGRA | BGR0 => {
            /* Stored in RGBA images, so reverse them */
            lut[0] = 2;
            lut[1] = 1;
            lut[2] = 0;
            lut[3] = 3;
        }
        _ => {
            lut[0] = 0;
            lut[1] = 1;
            lut[2] = 2;
            lut[3] = 3;
        }
    }

    if inv != 0 {
        let lut_tmp = *lut;
        for i in 0..4 {
            let idx = lut_tmp[i];
            if (0..4).contains(&idx) {
                lut[idx as usize] = i as i32;
            }
        }
    }
}

// ================================================= local libavutil helpers

/// `av_pix_fmt_count_planes` (libavutil/pixdesc.c) — literal component-based
/// port.  See module docs for why this is local (the workspace util port
/// differs for palette formats).
pub fn av_pix_fmt_count_planes(pix_fmt: i32) -> i32 {
    let Some(desc) = av_pix_fmt_desc_get(pix_fmt) else {
        return averror(EINVAL);
    };
    let mut planes = [false; 4];
    for i in 0..desc.nb_components.max(0) as usize {
        let plane = desc.comp[i].plane;
        // C writes planes[desc->comp[i].plane] = 1 without a bounds check
        // (UB for a malformed descriptor); the port skips out-of-range.
        if let Some(slot) = planes.get_mut(plane.max(0) as usize) {
            if plane >= 0 {
                *slot = true;
            }
        }
    }
    planes.iter().filter(|&&has| has).count() as i32
}

/// `get_pix_fmt_internal` (libavutil/pixdesc.c): exact-name lookup over
/// `0..AV_PIX_FMT_NB`.  `av_match_name()` alias matching is not ported (the
/// workspace descriptor table has no alias column; see module docs).
fn get_pix_fmt_internal(name: &str) -> Option<i32> {
    for fmt in 0..AV_PIX_FMT_NB {
        if let Some(desc) = av_pix_fmt_desc_get(fmt) {
            if desc.name == name {
                return Some(fmt);
            }
        }
    }
    None
}

/// `av_get_pix_fmt` (libavutil/pixdesc.c): name → pixel format, with the
/// `rgb32`→`argb` / `bgr32`→`abgr` aliases and the `le`/`be` suffix
/// fallback (little-endian host).
pub fn av_get_pix_fmt(name: &str) -> i32 {
    let aliased = match name {
        "rgb32" => "argb",
        "bgr32" => "abgr",
        _ => name,
    };
    if let Some(fmt) = get_pix_fmt_internal(aliased) {
        return fmt;
    }
    let with_suffix = format!("{aliased}le");
    get_pix_fmt_internal(&with_suffix).unwrap_or(AV_PIX_FMT_NONE)
}

/// `av_inv_q` (libavutil/rational.h static inline): `{ q.den, q.num }`.
#[must_use]
pub fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

// ================================================= filter data structures

/// `enum TestSrcVulkanMode` (vsrc_testsrc_vulkan.c).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TestSrcVulkanMode {
    /// `TESTSRC_COLOR` (0): the constant-colour mode (the only one).
    #[default]
    TestSrcColor = 0,
}

/// `TestSrcVulkanPushData` (vsrc_testsrc_vulkan.c): the compute shader
/// push constant, a 4x4 float matrix (one RGBA column per plane).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TestSrcVulkanPushData {
    pub color_data: [[f32; 4]; 4],
}

impl TestSrcVulkanPushData {
    /// The native-endian (little-endian on x86-64) byte rendering of the
    /// struct, exactly `sizeof(TestSrcVulkanPushData)` = 64 bytes as the C
    /// `memcpy`/push-constant upload would produce.
    #[must_use]
    pub fn as_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        for i in 0..4 {
            for j in 0..4 {
                let off = i * 16 + j * 4;
                out[off..off + 4].copy_from_slice(&self.color_data[i][j].to_le_bytes());
            }
        }
        out
    }
}

/// `TestSrcVulkanContext` (vsrc_testsrc_vulkan.c): the filter private data.
///
/// Field names/order mirror the C struct; the Rust layout differs (the C
/// `offsetof` values are used by the `AVOption` table, see module docs).
#[derive(Debug, Default)]
pub struct TestSrcVulkanContext {
    pub vkctx: FFVulkanContext,
    pub initialized: i32,
    pub e: FFVkExecPool,
    pub qf: Option<AVVulkanDeviceQueueFamily>,
    pub shd: FFVulkanShader,
    /// Only used by color_vulkan.
    pub color_rgba: [u8; 4],
    pub opts: TestSrcVulkanPushData,
    pub w: i32,
    pub h: i32,
    pub pw: i32,
    pub ph: i32,
    pub out_format_string: Option<String>,
    /// `enum AVColorRange`.
    pub out_range: i32,
    pub nb_frame: u32,
    pub time_base: AVRational,
    pub frame_rate: AVRational,
    pub pts: i64,
    /// Duration expressed in microseconds.
    pub duration: i64,
    /// Sample aspect ratio.
    pub sar: AVRational,
    /// Draw only the first frame, always put out the same picture.
    pub draw_once: i32,
    /// Draw only the first frame or in case of reset.
    pub draw_once_reset: i32,
    /// Cached reference containing the painted picture.
    pub picref: Option<AVFrame>,
}

// ================================================= priv access helpers

fn priv_ref(ctx: &FilterContextRef) -> Ref<'_, TestSrcVulkanContext> {
    Ref::map(ctx.borrow(), |c| {
        c.priv_
            .as_ref()
            .and_then(|p| p.downcast_ref::<TestSrcVulkanContext>())
            .expect("color_vulkan private data")
    })
}

fn priv_mut(ctx: &FilterContextRef) -> RefMut<'_, TestSrcVulkanContext> {
    RefMut::map(ctx.borrow_mut(), |c| {
        c.priv_
            .as_mut()
            .and_then(|p| p.downcast_mut::<TestSrcVulkanContext>())
            .expect("color_vulkan private data")
    })
}

/// Read the private struct's `out_format_string`/`w`/`h`/`frame_rate`/`sar`
/// without holding the borrow across later calls.
fn read_config(s: &TestSrcVulkanContext) -> (Option<String>, i32, i32, AVRational, AVRational) {
    (
        s.out_format_string.clone(),
        s.w,
        s.h,
        s.frame_rate,
        s.sar,
    )
}

// ================================================= init_filter

/// `static av_cold int init_filter(AVFilterContext *ctx, enum
/// TestSrcVulkanMode mode)` — literal port.
pub fn init_filter(ctx: &FilterContextRef, mode: TestSrcVulkanMode) -> i32 {
    let mut s = priv_mut(ctx);
    // Destructure once so the field borrows are disjoint (RefMut deref would
    // otherwise alias them).
    let TestSrcVulkanContext {
        vkctx,
        initialized,
        e,
        qf,
        shd,
        color_rgba,
        opts,
        out_range,
        draw_once,
        ..
    } = &mut *s;
    let mut err: i32;

    let planes = av_pix_fmt_count_planes(vkctx.output_format);
    let desc = av_pix_fmt_desc_get(vkctx.output_format);

    // RET(ff_vk_exec_pool_init(...)) — the qf find is not RET'd (it uses
    // goto fail directly).
    match ff_vk_qf_find(vkctx, VK_QUEUE_COMPUTE_BIT, 0) {
        Some(q) => {
            *qf = Some(q);
        }
        None => {
            av_log(None, AV_LOG_ERROR, "Device has no compute queues\n");
            err = averror(ENOTSUP);
            return err;
        }
    }

    // RET(ff_vk_exec_pool_init(vkctx, s->qf, &s->e, FF_VK_DEFAULT_EXEC_CONTEXTS, 0, 0, 0, NULL));
    {
        let q = qf.as_ref().expect("qf just set");
        err = ff_vk_exec_pool_init(
            vkctx,
            q,
            e,
            FF_VK_DEFAULT_EXEC_CONTEXTS,
            0,
            0,
            0,
            None,
        );
        if err < 0 {
            return err;
        }
    }

    // ff_vk_shader_load(&s->shd, VK_SHADER_STAGE_COMPUTE_BIT, NULL, (uint32_t []) { 32, 32, 1 }, 0);
    ff_vk_shader_load(shd, VK_SHADER_STAGE_COMPUTE_BIT, None, [32, 32, 1], 0);

    // ff_vk_shader_add_push_const(&s->shd, 0, sizeof(s->opts), VK_SHADER_STAGE_COMPUTE_BIT);
    ff_vk_shader_add_push_const(
        shd,
        0,
        std::mem::size_of::<TestSrcVulkanPushData>() as i32,
        VK_SHADER_STAGE_COMPUTE_BIT,
    );

    // const FFVulkanDescriptorSetBinding desc_set[] = { { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .stages = VK_SHADER_STAGE_COMPUTE_BIT, .elems = planes } };
    let desc_set = [FFVulkanDescriptorSetBinding {
        type_: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        stages: VK_SHADER_STAGE_COMPUTE_BIT,
        elems: planes as u32,
        ..Default::default()
    }];
    // ff_vk_shader_add_descriptor_set(vkctx, &s->shd, desc_set, 1, 0);
    ff_vk_shader_add_descriptor_set(vkctx, shd, &desc_set, 1, 0);

    if mode == TestSrcVulkanMode::TestSrcColor {
        // The C dereferences desc unconditionally here; an invalid format
        // is UB upstream.  The port returns EINVAL instead (see module
        // docs).  config_props validates the format first.
        let Some(desc) = desc else {
            return averror(EINVAL);
        };
        let mut rgb2yuv = [[0.0f64; 3]; 3];
        let mut rgbad = [0.0f64; 4];
        let mut yuvad = [0.0f64; 4];

        let is_rgb = desc.flags & AV_PIX_FMT_FLAG_RGB != 0;
        let csp = if is_rgb { AVCOL_SPC_RGB } else { AVCOL_SPC_SMPTE170M };

        *draw_once = 1;

        // if (!(desc->flags & AV_PIX_FMT_FLAG_RGB) && !(luma = av_csp_luma_coeffs_from_avcsp(csp)))
        //     return AVERROR(EINVAL);
        // else if (!(desc->flags & AV_PIX_FMT_FLAG_RGB))
        //     ff_fill_rgb2yuv_table(luma, rgb2yuv);
        let luma: Option<&'static AVLumaCoefficients> = if !is_rgb {
            match av_csp_luma_coeffs_from_avcsp(csp) {
                Some(l) => Some(l),
                None => return averror(EINVAL),
            }
        } else {
            None
        };
        if let Some(luma) = luma {
            ff_fill_rgb2yuv_table(luma, &mut rgb2yuv);
        }

        // for (int i = 0; i < 4; i++) rgbad[i] = s->color_rgba[i] / 255.0;
        for i in 0..4 {
            rgbad[i] = f64::from(color_rgba[i]) / 255.0;
        }

        // if (!(desc->flags & AV_PIX_FMT_FLAG_RGB)) ff_matrix_mul_3x3_vec(yuvad, rgbad, rgb2yuv);
        // else memcpy(yuvad, rgbad, sizeof(rgbad));
        if !is_rgb {
            // The C passes the double[4] arrays as double[3] (first 3
            // elements); the function writes only dst[0..3].
            let rgbad3 = [rgbad[0], rgbad[1], rgbad[2]];
            let mut yuvad3 = [0.0f64; 3];
            ff_matrix_mul_3x3_vec(&mut yuvad3, &rgbad3, &rgb2yuv);
            yuvad[0] = yuvad3[0];
            yuvad[1] = yuvad3[1];
            yuvad[2] = yuvad3[2];
        } else {
            yuvad.copy_from_slice(&rgbad);
        }

        // yuvad[3] = rgbad[3];
        yuvad[3] = rgbad[3];

        // if (!(desc->flags & AV_PIX_FMT_FLAG_RGB)) { ... range scaling ... }
        if !is_rgb {
            for i in 0..3 {
                let chroma = i > 0;
                if *out_range == AVCOL_RANGE_MPEG {
                    yuvad[i] *= (if chroma { 224.0 } else { 219.0 }) / 255.0;
                    yuvad[i] += (if chroma { 128.0 } else { 16.0 }) / 255.0;
                } else if chroma {
                    yuvad[i] += 0.5;
                }
            }
        }

        /* Ensure we place the alpha appropriately for gray formats */
        if desc.nb_components <= 2 {
            yuvad[1] = yuvad[3];
        }

        let mut color_comp = [0.0f32; 4];
        for i in 0..4 {
            color_comp[i] = yuvad[i] as f32;
        }

        let mut fmt_lut = [0i32; 4];
        ff_vk_set_perm(vkctx.output_format, &mut fmt_lut, 0);
        let mut c_off = 0usize;
        for i in 0..planes {
            for c in 0..desc.nb_components {
                if desc.comp[c as usize].plane == i {
                    let comp = &desc.comp[c as usize];
                    // int off = desc->comp[c].offset / (FFALIGN(desc->comp[c].depth, 8)/8);
                    let bytes_per_sample = ((comp.depth + 7) & !7) / 8;
                    let off = if bytes_per_sample != 0 {
                        comp.offset / bytes_per_sample
                    } else {
                        0
                    };
                    // s->opts.color_data[i][off] = color_comp[fmt_lut[c_off++]];
                    if let Some(plane) = opts.color_data.get_mut(i.max(0) as usize) {
                        if let Some(slot) = plane.get_mut(off.max(0) as usize) {
                            *slot = color_comp[fmt_lut[c_off] as usize];
                        }
                    }
                    c_off += 1;
                }
            }
        }

        // RET(ff_vk_shader_link(vkctx, &s->shd, ff_color_comp_spv_data, ff_color_comp_spv_len, "main"));
        err = ff_vk_shader_link(
            vkctx,
            shd,
            FF_COLOR_COMP_SPV_DATA,
            FF_COLOR_COMP_SPV_LEN,
            "main",
        );
        if err < 0 {
            return err;
        }
    }

    // RET(ff_vk_shader_register_exec(vkctx, &s->e, &s->shd));
    err = ff_vk_shader_register_exec(vkctx, e, shd);
    if err < 0 {
        return err;
    }

    *initialized = 1;
    err
}

// ================================================= testsrc_vulkan_activate

/// `static int testsrc_vulkan_activate(AVFilterContext *ctx)` — literal
/// port.
pub fn testsrc_vulkan_activate(ctx: &FilterContextRef) -> i32 {
    let outlink: FilterLinkRef = {
        let c = ctx.borrow();
        c.outputs
            .first()
            .cloned()
            .flatten()
            .expect("color_vulkan output link")
    };
    let planes = {
        let s = priv_ref(ctx);
        av_pix_fmt_count_planes(s.vkctx.output_format)
    };

    let initialized = { priv_ref(ctx).initialized };
    if initialized == 0 {
        let mode = TestSrcVulkanMode::TestSrcColor;
        let err = init_filter(ctx, mode);
        if err < 0 {
            return err;
        }
    }

    if ff_outlink_frame_wanted(&outlink) == 0 {
        return FFERROR_NOT_READY;
    }

    // if (s->duration >= 0 && av_rescale_q(s->pts, s->time_base, AV_TIME_BASE_Q) >= s->duration)
    let (duration, pts, time_base) = {
        let s = priv_ref(ctx);
        (s.duration, s.pts, s.time_base)
    };
    if duration >= 0 && av_rescale_q(pts, time_base, av_get_time_base_q()) >= duration {
        // ff_outlink_set_status(outlink, AVERROR_EOF, s->pts);
        ff_avfilter_link_set_in_status(&outlink, AVERROR_EOF, pts);
        return 0;
    }

    let draw_once = { priv_ref(ctx).draw_once };
    let frame: Option<AVFrame>;
    if draw_once != 0 {
        let draw_once_reset = { priv_ref(ctx).draw_once_reset };
        if draw_once_reset != 0 {
            // av_frame_free(&s->picref); s->draw_once_reset = 0;
            let mut s = priv_mut(ctx);
            av_frame_free(&mut s.picref);
            s.draw_once_reset = 0;
        }
        let has_picref = { priv_ref(ctx).picref.is_some() };
        if !has_picref {
            let (w, h) = {
                let s = priv_ref(ctx);
                (s.w, s.h)
            };
            // s->picref = ff_get_video_buffer(outlink, s->w, s->h);
            let picref = match ff_get_video_buffer(&outlink, w, h) {
                Some(p) => p,
                None => return averror(ENOMEM),
            };
            // err = ff_vk_filter_process_simple(&s->vkctx, &s->e, &s->shd, s->picref, NULL,
            //                                   VK_NULL_HANDLE, planes, &s->opts, sizeof(s->opts));
            let err = {
                let s = priv_ref(ctx);
                let push = s.opts.as_bytes();
                ff_vk_filter_process_simple(
                    &s.vkctx,
                    &s.e,
                    &s.shd,
                    Some(&picref),
                    None,
                    VK_NULL_HANDLE,
                    planes as u32,
                    &push,
                )
            };
            if err < 0 {
                return err;
            }
            let mut s = priv_mut(ctx);
            s.picref = Some(picref);
        }
        // frame = av_frame_clone(s->picref);
        frame = {
            let s = priv_ref(ctx);
            av_frame_clone(s.picref.as_ref().expect("picref just set"))
        };
    } else {
        let (w, h) = {
            let s = priv_ref(ctx);
            (s.w, s.h)
        };
        // frame = ff_get_video_buffer(outlink, s->w, s->h);
        frame = ff_get_video_buffer(&outlink, w, h);
    }

    let mut frame = match frame {
        Some(f) => f,
        None => return averror(ENOMEM),
    };

    // frame->pts = s->pts; frame->duration = 1; frame->flags = AV_FRAME_FLAG_KEY;
    // frame->pict_type = AV_PICTURE_TYPE_I; frame->sample_aspect_ratio = s->sar;
    let (pts, sar, draw_once) = {
        let s = priv_ref(ctx);
        (s.pts, s.sar, s.draw_once)
    };
    frame.pts = pts;
    frame.duration = 1;
    frame.flags = AV_FRAME_FLAG_KEY;
    frame.pict_type = picture_type::I;
    frame.sample_aspect_ratio = sar;

    if draw_once == 0 {
        let err = {
            let s = priv_ref(ctx);
            let push = s.opts.as_bytes();
            ff_vk_filter_process_simple(
                &s.vkctx,
                &s.e,
                &s.shd,
                Some(&frame),
                None,
                VK_NULL_HANDLE,
                planes as u32,
                &push,
            )
        };
        if err < 0 {
            // av_frame_free(&frame); return err;
            return err;
        }
    }

    // s->pts++; s->nb_frame++;
    {
        let mut s = priv_mut(ctx);
        s.pts = s.pts.wrapping_add(1);
        s.nb_frame = s.nb_frame.wrapping_add(1);
    }

    // return ff_filter_frame(outlink, frame);
    ff_filter_frame(&outlink, frame)
}

// ================================================= testsrc_vulkan_config_props

/// `static int testsrc_vulkan_config_props(AVFilterLink *outlink)` —
/// literal port.
pub fn testsrc_vulkan_config_props(outlink: &FilterLinkRef) -> i32 {
    let src = {
        let l = outlink.borrow();
        l.src.as_ref().and_then(|w| w.upgrade()).expect("outlink source")
    };

    let (out_format_string, w, h, frame_rate, sar) = {
        let s = priv_ref(&src);
        read_config(&s)
    };

    // if (!s->out_format_string) vkctx->output_format = AV_PIX_FMT_YUV444P;
    // else { vkctx->output_format = av_get_pix_fmt(s->out_format_string);
    //        if (NONE) { av_log("Invalid output format.\n"); return EINVAL; } }
    let output_format = match out_format_string {
        None => AV_PIX_FMT_YUV444P,
        Some(name) => {
            let fmt = av_get_pix_fmt(&name);
            if fmt == AV_PIX_FMT_NONE {
                av_log(None, AV_LOG_ERROR, "Invalid output format.\n");
                return averror(EINVAL);
            }
            fmt
        }
    };

    // err = ff_vk_filter_init_context(outlink->src, vkctx, NULL, s->w, s->h, vkctx->output_format);
    {
        let mut s = priv_mut(&src);
        let TestSrcVulkanContext { vkctx, .. } = &mut *s;
        vkctx.output_format = output_format;
        let err = ff_vk_filter_init_context(&src, vkctx, None, w, h, output_format);
        if err < 0 {
            return err;
        }
    }

    // l->hw_frames_ctx = av_buffer_ref(vkctx->frames_ref);
    let hw_frames_ctx = {
        let s = priv_ref(&src);
        s.vkctx.frames_ref.as_ref().and_then(av_buffer_ref)
    };
    if hw_frames_ctx.is_none() {
        return averror(ENOMEM);
    }

    // s->time_base = av_inv_q(s->frame_rate); s->nb_frame = 0; s->pts = 0;
    // s->vkctx.output_width = s->w; s->vkctx.output_height = s->h;
    let time_base = av_inv_q(frame_rate);
    {
        let mut s = priv_mut(&src);
        let TestSrcVulkanContext {
            vkctx,
            time_base: tb,
            nb_frame,
            pts,
            ..
        } = &mut *s;
        *tb = time_base;
        *nb_frame = 0;
        *pts = 0;
        vkctx.output_width = w;
        vkctx.output_height = h;
    }

    // outlink->w = s->w; outlink->h = s->h; outlink->sample_aspect_ratio = s->sar;
    // l->frame_rate = s->frame_rate; outlink->time_base = s->time_base;
    {
        let mut l = outlink.borrow_mut();
        l.hw_frames_ctx = hw_frames_ctx;
        l.w = w;
        l.h = h;
        l.sample_aspect_ratio = sar;
        l.frame_rate = frame_rate;
        l.time_base = time_base;
    }

    0
}

// ================================================= testsrc_vulkan_uninit

/// `static void testsrc_vulkan_uninit(AVFilterContext *avctx)` — literal
/// port.
pub fn testsrc_vulkan_uninit(ctx: &FilterContextRef) {
    let mut s = priv_mut(ctx);
    // Destructure once so the field borrows are disjoint (RefMut deref would
    // otherwise alias them).
    let TestSrcVulkanContext {
        vkctx,
        e,
        shd,
        picref,
        initialized,
        ..
    } = &mut *s;
    // av_frame_free(&s->picref);
    av_frame_free(picref);
    // ff_vk_exec_pool_free(vkctx, &s->e);
    ff_vk_exec_pool_free(vkctx, e);
    // ff_vk_shader_free(vkctx, &s->shd);
    ff_vk_shader_free(vkctx, shd);
    // ff_vk_uninit(&s->vkctx);
    ff_vk_uninit(vkctx);
    *initialized = 0;
}

// ================================================= AVOptions

/// `OFFSET(x)` / `FLAGS` (vsrc_testsrc_vulkan.c): the C `offsetof` values
/// of `TestSrcVulkanContext` (dumped by the oracle harness) and the option
/// flags.
const FLAGS: i32 = AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_VIDEO_PARAM;
/// C `offsetof(TestSrcVulkanContext, color_rgba)`.
const OFF_COLOR_RGBA: usize = 2520;
/// C `offsetof(TestSrcVulkanContext, w)`.
const OFF_W: usize = 2588;
/// C `offsetof(TestSrcVulkanContext, out_format_string)`.
const OFF_OUT_FORMAT_STRING: usize = 2608;
/// C `offsetof(TestSrcVulkanContext, out_range)`.
const OFF_OUT_RANGE: usize = 2616;
/// C `offsetof(TestSrcVulkanContext, frame_rate)`.
const OFF_FRAME_RATE: usize = 2632;
/// C `offsetof(TestSrcVulkanContext, duration)`.
const OFF_DURATION: usize = 2648;
/// C `offsetof(TestSrcVulkanContext, sar)`.
const OFF_SAR: usize = 2656;
/// C `sizeof(TestSrcVulkanContext)`.
const PRIV_SIZE: usize = 2680;

/// `COMMON_OPTS` + the color_vulkan options: `color_vulkan_options[]`.
#[must_use]
pub fn color_vulkan_options() -> Vec<AVOption> {
    vec![
        AVOption::new(
            "color",
            "set color",
            OFF_COLOR_RGBA,
            AVOptionType::COLOR,
            OptDefaultValue::Str(Some("black".to_string())),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS),
        AVOption::new(
            "c",
            "set color",
            OFF_COLOR_RGBA,
            AVOptionType::COLOR,
            OptDefaultValue::Str(Some("black".to_string())),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS),
        AVOption::new(
            "size",
            "set video size",
            OFF_W,
            AVOptionType::IMAGE_SIZE,
            OptDefaultValue::Str(Some("1920x1080".to_string())),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS),
        AVOption::new(
            "s",
            "set video size",
            OFF_W,
            AVOptionType::IMAGE_SIZE,
            OptDefaultValue::Str(Some("1920x1080".to_string())),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS),
        AVOption::new(
            "rate",
            "set video rate",
            OFF_FRAME_RATE,
            AVOptionType::VIDEO_RATE,
            OptDefaultValue::Str(Some("60".to_string())),
        )
        .range(0.0, i32::MAX as f64)
        .flags_bits(FLAGS),
        AVOption::new(
            "r",
            "set video rate",
            OFF_FRAME_RATE,
            AVOptionType::VIDEO_RATE,
            OptDefaultValue::Str(Some("60".to_string())),
        )
        .range(0.0, i32::MAX as f64)
        .flags_bits(FLAGS),
        AVOption::new(
            "duration",
            "set video duration",
            OFF_DURATION,
            AVOptionType::DURATION,
            OptDefaultValue::Int(-1),
        )
        .range(-1.0, i64::MAX as f64)
        .flags_bits(FLAGS),
        AVOption::new(
            "d",
            "set video duration",
            OFF_DURATION,
            AVOptionType::DURATION,
            OptDefaultValue::Int(-1),
        )
        .range(-1.0, i64::MAX as f64)
        .flags_bits(FLAGS),
        AVOption::new(
            "sar",
            "set video sample aspect ratio",
            OFF_SAR,
            AVOptionType::RATIONAL,
            OptDefaultValue::Double(1.0),
        )
        .range(0.0, i32::MAX as f64)
        .flags_bits(FLAGS),
        AVOption::new(
            "format",
            "Output video format (software format of hardware frames)",
            OFF_OUT_FORMAT_STRING,
            AVOptionType::STRING,
            OptDefaultValue::Str(None),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS),
        AVOption::new(
            "out_range",
            "Output colour range (from 0 to 2) (default 0)",
            OFF_OUT_RANGE,
            AVOptionType::INT,
            OptDefaultValue::Int(AVCOL_RANGE_UNSPECIFIED as i64),
        )
        .range(AVCOL_RANGE_UNSPECIFIED as f64, AVCOL_RANGE_JPEG as f64)
        .flags_bits(FLAGS)
        .unit("range"),
        AVOption::new(
            "full",
            "Full range",
            0,
            AVOptionType::CONST,
            OptDefaultValue::Int(AVCOL_RANGE_JPEG as i64),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS)
        .unit("range"),
        AVOption::new(
            "limited",
            "Limited range",
            0,
            AVOptionType::CONST,
            OptDefaultValue::Int(AVCOL_RANGE_MPEG as i64),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS)
        .unit("range"),
        AVOption::new(
            "jpeg",
            "Full range",
            0,
            AVOptionType::CONST,
            OptDefaultValue::Int(AVCOL_RANGE_JPEG as i64),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS)
        .unit("range"),
        AVOption::new(
            "mpeg",
            "Limited range",
            0,
            AVOptionType::CONST,
            OptDefaultValue::Int(AVCOL_RANGE_MPEG as i64),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS)
        .unit("range"),
        AVOption::new(
            "tv",
            "Limited range",
            0,
            AVOptionType::CONST,
            OptDefaultValue::Int(AVCOL_RANGE_MPEG as i64),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS)
        .unit("range"),
        AVOption::new(
            "pc",
            "Full range",
            0,
            AVOptionType::CONST,
            OptDefaultValue::Int(AVCOL_RANGE_JPEG as i64),
        )
        .range(0.0, 0.0)
        .flags_bits(FLAGS)
        .unit("range"),
    ]
}

/// `color_vulkan_class` (`AVFILTER_DEFINE_CLASS(color_vulkan)`).
#[must_use]
pub fn color_vulkan_class() -> AVClass {
    AVClass {
        class_name: "color_vulkan",
        item_name: None,
        option: color_vulkan_options(),
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

// ================================================= FFFilter

/// `ff_vsrc_color_vulkan` (`const FFFilter ff_vsrc_color_vulkan`).
///
/// Built fresh on each call because `AVFilter` owns `Vec`s (the C object is
/// a static const).  `priv_size` is the C `sizeof(TestSrcVulkanContext)`
/// (2680), not the Rust struct size (the private object is a plain struct,
/// see module docs).
#[must_use]
pub fn ff_vsrc_color_vulkan() -> AVFilter {
    AVFilter {
        name: "color_vulkan",
        description: Some("Generate a constant color (Vulkan)"),
        inputs: Vec::new(),
        outputs: vec![AVFilterPad {
            config_props: Some(testsrc_vulkan_config_props),
            ..AVFilterPad::new("default", AVMEDIA_TYPE_VIDEO)
        }],
        priv_class: Some(color_vulkan_class()),
        flags: AVFILTER_FLAG_HWDEVICE,
        init: Some(ff_vk_filter_init),
        uninit: Some(testsrc_vulkan_uninit),
        priv_size: PRIV_SIZE,
        activate: Some(testsrc_vulkan_activate),
        flags_internal: FF_FILTER_FLAG_HWFRAME_AWARE,
        ..Default::default()
    }
}

// ================================================= construction

/// Read the option fields back out of an `OptObject` laid out at the C
/// `offsetof` values into a [`TestSrcVulkanContext`].
fn read_options(obj: &OptObject) -> TestSrcVulkanContext {
    let data = obj.data();
    let mut s = TestSrcVulkanContext::default();
    s.color_rgba = [
        data[OFF_COLOR_RGBA],
        data[OFF_COLOR_RGBA + 1],
        data[OFF_COLOR_RGBA + 2],
        data[OFF_COLOR_RGBA + 3],
    ];
    s.w = i32::from_le_bytes(data[OFF_W..OFF_W + 4].try_into().expect("w bytes"));
    s.h = i32::from_le_bytes(data[OFF_W + 4..OFF_W + 8].try_into().expect("h bytes"));
    s.out_range =
        i32::from_le_bytes(data[OFF_OUT_RANGE..OFF_OUT_RANGE + 4].try_into().expect("range"));
    s.frame_rate = AVRational::new(
        i32::from_le_bytes(
            data[OFF_FRAME_RATE..OFF_FRAME_RATE + 4]
                .try_into()
                .expect("rate num"),
        ),
        i32::from_le_bytes(
            data[OFF_FRAME_RATE + 4..OFF_FRAME_RATE + 8]
                .try_into()
                .expect("rate den"),
        ),
    );
    s.duration = i64::from_le_bytes(
        data[OFF_DURATION..OFF_DURATION + 8]
            .try_into()
            .expect("duration"),
    );
    s.sar = AVRational::new(
        i32::from_le_bytes(data[OFF_SAR..OFF_SAR + 4].try_into().expect("sar num")),
        i32::from_le_bytes(data[OFF_SAR + 4..OFF_SAR + 8].try_into().expect("sar den")),
    );
    // AV_OPT_ALLOW_NULL distinguishes an unset string (NULL upstream) from
    // one explicitly set to the empty string.
    let mut out_val: Option<String> = None;
    let ret = av_opt_get(obj, "format", AV_OPT_ALLOW_NULL, &mut out_val);
    s.out_format_string = if ret >= 0 { out_val } else { None };
    s
}

/// Allocate a `color_vulkan` filter context with the option defaults
/// applied (the canonical constructor).
///
/// `ff_filter_alloc` sets up the class, pads, `execute` and threading
/// fields and applies the option defaults to a transient [`OptObject`] of
/// the C private size; the defaults are then read back into the plain
/// [`TestSrcVulkanContext`] installed as `priv_`.
#[must_use]
pub fn color_vulkan_context() -> FilterContextRef {
    let filter = ff_vsrc_color_vulkan();
    let ctx = ff_filter_alloc(Some(&filter), None).expect("color_vulkan filter alloc");
    let s = {
        let c = ctx.borrow();
        let obj = c
            .priv_
            .as_ref()
            .and_then(|p| p.downcast_ref::<OptObject>())
            .expect("color_vulkan OptObject priv");
        read_options(obj)
    };
    ctx.borrow_mut().priv_ = Some(Box::new(s));
    ctx
}

/// `avfilter_init_str(ctx, args)` restricted to this filter's options.
///
/// Mirrors the upstream order: parse the args, apply them with
/// `av_opt_set_defaults` + `av_opt_set_dict2` on a fresh `OptObject` (C
/// private size / C offsets), read the fields back into the private
/// struct, run the filter's `init` callback, set `AV_CLASS_STATE_INITIALIZED`
/// and only then report unknown options (`AVERROR_OPTION_NOT_FOUND`).
/// Generic options (`threads`, `enable`, ...) are not applied (documented
/// limit).  A second call returns `AVERROR(EINVAL)` ("Filter already
/// initialized").
pub fn color_vulkan_init_str(ctx: &FilterContextRef, args: Option<&str>) -> i32 {
    if ctx.borrow().state_flags & AV_CLASS_STATE_INITIALIZED != 0 {
        av_log(None, AV_LOG_ERROR, "Filter already initialized\n");
        return averror(EINVAL);
    }

    // Install the plain struct private data now (seeded with the option
    // defaults `ff_filter_alloc` applied to the transient `OptObject`), so
    // `uninit` always sees a struct even when option application fails
    // downstream (upstream keeps the whole private struct in place).
    {
        let mut c = ctx.borrow_mut();
        let already_struct = c
            .priv_
            .as_ref()
            .is_some_and(|p| p.is::<TestSrcVulkanContext>());
        if !already_struct {
            let s = {
                let obj = c
                    .priv_
                    .as_ref()
                    .and_then(|p| p.downcast_ref::<OptObject>())
                    .expect("color_vulkan OptObject priv");
                read_options(obj)
            };
            c.priv_ = Some(Box::new(s));
        }
    }

    let class = ctx.borrow().filter.priv_class.clone();
    let mut options: Option<AVDictionary> = None;
    if let Some(args) = args {
        if !args.is_empty() {
            let ret = ff_filter_opt_parse(None, class.as_ref(), &mut options, args);
            if ret < 0 {
                return ret;
            }
        }
    }

    // av_opt_set_dict2(ctx, options, AV_OPT_SEARCH_CHILDREN) on the priv.
    let class = match class {
        Some(c) => c,
        None => return averror(EINVAL),
    };
    let mut obj = OptObject::with_size(Arc::new(class), PRIV_SIZE);
    av_opt_set_defaults(&mut obj);
    let ret = av_opt_set_dict2(&mut obj, &mut options, AV_OPT_SEARCH_CHILDREN);

    // Copy the parsed fields back into the private struct even on failure:
    // upstream applies the options in place, so a mid-chain error leaves the
    // successfully-applied prefix visible.
    let s = read_options(&obj);
    ctx.borrow_mut().priv_ = Some(Box::new(s));

    if ret < 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Error applying generic filter options.\n",
        );
        return ret;
    }

    // Threading: the filter has no AVFILTER_FLAG_SLICE_THREADS, so
    // avfilter_init_dict clears thread_type.
    ctx.borrow_mut().thread_type = 0;

    // fffilter(ctx->filter)->init(ctx)
    if let Some(init) = ctx.borrow().filter.init {
        let ret = init(ctx);
        if ret < 0 {
            return ret;
        }
    }

    ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;

    // Remaining dictionary entries are unknown options.
    if let Some(dict) = options.as_ref() {
        if let Some(e) = av_dict_iterate(Some(dict), None) {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("No such option: {}.\n", e.key),
            );
            return AVERROR_OPTION_NOT_FOUND;
        }
    }

    0
}
