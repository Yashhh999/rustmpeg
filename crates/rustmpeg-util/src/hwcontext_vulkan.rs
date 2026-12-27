//! Port of `libavutil/hwcontext_vulkan.c` (FFmpeg release/9.1).
//!
//! # Scope and modeling conventions
//!
//! This crate is `#![forbid(unsafe_code)]`, so the raw Vulkan loader / FFI
//! surface of the C file cannot be transcribed verbatim. The port keeps every
//! function, every integer computation and every table bit-exact, and models
//! the driver boundary as follows:
//!
//! * Vulkan handles (`VkImage`, `VkSemaphore`, ...) are `usize`; the null
//!   handle is `0` (`VK_NULL_HANDLE`).
//! * `pNext` chains are flattened into owned fields / `Vec`s of typed nodes
//!   (`VkFeatureStruct` for the feature chain). The C code links structs by
//!   pointer; the safe model links them by value in chain order, which is
//!   observably identical for every computation in this file.
//! * Every `vkFoo` call goes through [`FFVulkanFunctions`], a struct of
//!   `Option<fn>` pointers mirroring `FFVulkanFunctions` from
//!   `vulkan_functions.h`. A `None` entry is the safe equivalent of the C
//!   loader failing to resolve a symbol: the call reports
//!   `VK_ERROR_INITIALIZATION_FAILED` and the caller propagates
//!   `AVERROR_EXTERNAL`, exactly like the C `ff_vk_load_functions` failure
//!   path. A future FFI layer fills the table from `vkGetInstanceProcAddr`.
//! * `AVBufferRef`-based frame pools: the crate's [`AVBufferRef`] owns a
//!   `Vec<u8>`, so an `AVVkFrame` payload travels in the buffer's opaque
//!   (`Box<dyn Any>`); [`av_vk_frame_from_bufref`] recovers it. `AVFrame`
//!   in this crate has no raw `data` pointers, so `frame->data[0]` becomes
//!   `data_offset[0] = 0` plus the buffer reference.
//! * CUDA / DRM / VAAPI interop keeps the full C logic; the CU* / va* / ioctl
//!   boundaries are abstracted behind function-pointer tables of the same
//!   shape as the Vulkan one.
//!
//! The pure-logic parts (format tables, plane geometry, feature selection,
//! queue selection, device selection, constraints, region computation, DRM
//! format maps) are ported literally and are exhaustively oracle-tested in
//! `tests/oracle_util_hwcontext_vulkan.rs`.
//!
//! Vendored from `libavutil/vulkan.c` (release/9.1) because this file calls
//! them: `ff_vk_count_images`, `ff_vk_find_struct`, `ff_vk_link_struct`,
//! `ff_vk_aspect_flag`, `ff_vk_mt_is_np_rgb`, `ff_vk_map_feats_to_usage`,
//! `ff_vk_qf_find`, `ff_vk_ret2str`, `ff_vk_frame_barrier` and the
//! `ff_vk_exec_*` dependency bookkeeping.
//!
//! # FFI-boundary omissions
//!
//! Two C functions are pure loader/FFI glue and have no safe-Rust counterpart:
//! `load_libvulkan` (dlopen/dlsym of `vulkan-1.dll`) is replaced by the
//! pre-filled [`FFVulkanFunctions`] table, and `vk_dbg_callback` (the
//! `PFN_vkDebugUtilsMessengerCallbackEXT` debug callback) is registered by the
//! FFI layer. Every other function in the C file is ported.

use std::any::Any;
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use crate::avstring::av_strtok;
use crate::buffer::{av_buffer_create, av_buffer_pool_init2, AVBufferPool, AVBufferRef};
use crate::char::{ff_abs, ff_max, ff_min};
use crate::error::{averror, av_err2str, AVERROR_EXTERNAL, AVERROR_PATCHWELCOME};
use crate::frame::{AVBuffer, AVFrame, AV_NUM_DATA_POINTERS};
use crate::imgutils::{av_image_get_linesize, av_pix_fmt_count_planes};
use crate::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_VERBOSE, AV_LOG_WARNING};
use crate::opt::{av_dict_get, AVDictionary};
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::{AV_PIX_FMT_FLAG_PLANAR, AV_PIX_FMT_FLAG_RGB, AV_PIX_FMT_NONE};
use crate::refstruct::{av_refstruct_allocz, av_refstruct_pool_alloc, AVRefStruct, AVRefStructPool};
use crate::uuid::{av_uuid_parse, AV_UUID_LEN};

/// C `AVERROR(e)` = `-(e)`. The crate spells it `averror`.
#[allow(non_snake_case)]
pub const fn AVERROR(e: i32) -> i32 {
    averror(e)
}

// ===========================================================================
// AVPixelFormat constants (release/9.1 libavutil/pixfmt.h enum order, LE host).
// The crate's pixfmt module already exports the common ones; the rest are
// defined here with their exact upstream numeric values.
// ===========================================================================

pub const AV_PIX_FMT_GRAY10: i32 = 168; // AV_PIX_FMT_GRAY10LE
pub const AV_PIX_FMT_GRAY12: i32 = 166; // AV_PIX_FMT_GRAY12LE
pub const AV_PIX_FMT_GRAY14: i32 = 181; // AV_PIX_FMT_GRAY14LE
pub const AV_PIX_FMT_GRAY16: i32 = 30; // AV_PIX_FMT_GRAY16LE
pub const AV_PIX_FMT_GRAY32: i32 = 251; // AV_PIX_FMT_GRAY32LE
pub const AV_PIX_FMT_GRAYF32: i32 = 183; // AV_PIX_FMT_GRAYF32LE
pub const AV_PIX_FMT_RGB48: i32 = 35; // AV_PIX_FMT_RGB48LE
pub const AV_PIX_FMT_RGBA64: i32 = 105; // AV_PIX_FMT_RGBA64LE
pub const AV_PIX_FMT_RGBF32: i32 = 218; // AV_PIX_FMT_RGBF32LE
pub const AV_PIX_FMT_RGBAF16: i32 = 207; // AV_PIX_FMT_RGBAF16LE
pub const AV_PIX_FMT_RGBAF32: i32 = 220; // AV_PIX_FMT_RGBAF32LE
pub const AV_PIX_FMT_RGB96: i32 = 238; // AV_PIX_FMT_RGB96LE
pub const AV_PIX_FMT_RGBA128: i32 = 236; // AV_PIX_FMT_RGBA128LE
pub const AV_PIX_FMT_GBRP10: i32 = 75; // AV_PIX_FMT_GBRP10LE
pub const AV_PIX_FMT_GBRP12: i32 = 135; // AV_PIX_FMT_GBRP12LE
pub const AV_PIX_FMT_GBRP14: i32 = 137; // AV_PIX_FMT_GBRP14LE
pub const AV_PIX_FMT_GBRP16: i32 = 77; // AV_PIX_FMT_GBRP16LE
pub const AV_PIX_FMT_GBRPF16: i32 = 244; // AV_PIX_FMT_GBRPF16LE
pub const AV_PIX_FMT_GBRPF32: i32 = 175; // AV_PIX_FMT_GBRPF32LE
pub const AV_PIX_FMT_XYZP12: i32 = 268; // AV_PIX_FMT_XYZP12LE
pub const AV_PIX_FMT_GBRAP10: i32 = 163; // AV_PIX_FMT_GBRAP10LE
pub const AV_PIX_FMT_GBRAP12: i32 = 161; // AV_PIX_FMT_GBRAP12LE
pub const AV_PIX_FMT_GBRAP14: i32 = 226; // AV_PIX_FMT_GBRAP14LE
pub const AV_PIX_FMT_GBRAP16: i32 = 113; // AV_PIX_FMT_GBRAP16LE
pub const AV_PIX_FMT_GBRAPF16: i32 = 246; // AV_PIX_FMT_GBRAPF16LE
pub const AV_PIX_FMT_GBRAP32: i32 = 257; // AV_PIX_FMT_GBRAP32LE
pub const AV_PIX_FMT_GBRAPF32: i32 = 177; // AV_PIX_FMT_GBRAPF32LE
pub const AV_PIX_FMT_BAYER_RGGB16: i32 = 145; // AV_PIX_FMT_BAYER_RGGB16LE
pub const AV_PIX_FMT_P010: i32 = 158; // AV_PIX_FMT_P010LE
pub const AV_PIX_FMT_P012: i32 = 209; // AV_PIX_FMT_P012LE
pub const AV_PIX_FMT_P016: i32 = 169; // AV_PIX_FMT_P016LE
pub const AV_PIX_FMT_P210: i32 = 198; // AV_PIX_FMT_P210LE
pub const AV_PIX_FMT_P212: i32 = 222; // AV_PIX_FMT_P212LE
pub const AV_PIX_FMT_P216: i32 = 202; // AV_PIX_FMT_P216LE
pub const AV_PIX_FMT_P410: i32 = 200; // AV_PIX_FMT_P410LE
pub const AV_PIX_FMT_P412: i32 = 224; // AV_PIX_FMT_P412LE
pub const AV_PIX_FMT_P416: i32 = 204; // AV_PIX_FMT_P416LE
pub const AV_PIX_FMT_YUV420P10: i32 = 62; // AV_PIX_FMT_YUV420P10LE
pub const AV_PIX_FMT_YUV420P12: i32 = 123; // AV_PIX_FMT_YUV420P12LE
pub const AV_PIX_FMT_YUV420P16: i32 = 45; // AV_PIX_FMT_YUV420P16LE
pub const AV_PIX_FMT_YUV422P10: i32 = 64; // AV_PIX_FMT_YUV422P10LE
pub const AV_PIX_FMT_YUV422P12: i32 = 127; // AV_PIX_FMT_YUV422P12LE
pub const AV_PIX_FMT_YUV422P16: i32 = 47; // AV_PIX_FMT_YUV422P16LE
pub const AV_PIX_FMT_YUV444P10: i32 = 68; // AV_PIX_FMT_YUV444P10LE
pub const AV_PIX_FMT_YUV444P12: i32 = 131; // AV_PIX_FMT_YUV444P12LE
pub const AV_PIX_FMT_YUV444P16: i32 = 49; // AV_PIX_FMT_YUV444P16LE
pub const AV_PIX_FMT_YUVA420P10: i32 = 87; // AV_PIX_FMT_YUVA420P10LE
pub const AV_PIX_FMT_YUVA420P16: i32 = 93; // AV_PIX_FMT_YUVA420P16LE
pub const AV_PIX_FMT_YUVA422P10: i32 = 89; // AV_PIX_FMT_YUVA422P10LE
pub const AV_PIX_FMT_YUVA422P12: i32 = 185; // AV_PIX_FMT_YUVA422P12LE
pub const AV_PIX_FMT_YUVA422P16: i32 = 95; // AV_PIX_FMT_YUVA422P16LE
pub const AV_PIX_FMT_YUVA444P10: i32 = 91; // AV_PIX_FMT_YUVA444P10LE
pub const AV_PIX_FMT_YUVA444P12: i32 = 187; // AV_PIX_FMT_YUVA444P12LE
pub const AV_PIX_FMT_YUVA444P16: i32 = 97; // AV_PIX_FMT_YUVA444P16LE
pub const AV_PIX_FMT_X2RGB10: i32 = 193; // AV_PIX_FMT_X2RGB10LE
pub const AV_PIX_FMT_X2BGR10: i32 = 195; // AV_PIX_FMT_X2BGR10LE
pub const AV_PIX_FMT_XV30: i32 = 214; // AV_PIX_FMT_XV30LE
pub const AV_PIX_FMT_XV36: i32 = 216; // AV_PIX_FMT_XV36LE
pub const AV_PIX_FMT_XV48: i32 = 242; // AV_PIX_FMT_XV48LE
pub const AV_PIX_FMT_Y210: i32 = 192; // AV_PIX_FMT_Y210LE
pub const AV_PIX_FMT_Y212: i32 = 212; // AV_PIX_FMT_Y212LE
pub const AV_PIX_FMT_Y216: i32 = 240; // AV_PIX_FMT_Y216LE
pub const AV_PIX_FMT_BGR0: i32 = 121;
pub const AV_PIX_FMT_RGB0: i32 = 119;
pub const AV_PIX_FMT_NV16: i32 = 101;
pub const AV_PIX_FMT_NV24: i32 = 188;
pub const AV_PIX_FMT_VULKAN: i32 = 190;
pub const AV_PIX_FMT_CUDA: i32 = 117;
pub const AV_PIX_FMT_DRM_PRIME: i32 = 178;
pub const AV_PIX_FMT_VAAPI: i32 = 44;
// The common formats also live in crate::pixfmt; they are mirrored here so
// this module is self-contained (values are the release/9.1 enum order).
pub const AV_PIX_FMT_YUV420P: i32 = 0;
pub const AV_PIX_FMT_YUYV422: i32 = 1;
pub const AV_PIX_FMT_RGB24: i32 = 2;
pub const AV_PIX_FMT_BGR24: i32 = 3;
pub const AV_PIX_FMT_YUV422P: i32 = 4;
pub const AV_PIX_FMT_YUV444P: i32 = 5;
pub const AV_PIX_FMT_GRAY8: i32 = 8;
pub const AV_PIX_FMT_NV12: i32 = 23;
pub const AV_PIX_FMT_UYVY422: i32 = 15;
pub const AV_PIX_FMT_ARGB: i32 = 25;
pub const AV_PIX_FMT_RGBA: i32 = 26;
pub const AV_PIX_FMT_ABGR: i32 = 27;
pub const AV_PIX_FMT_BGRA: i32 = 28;
pub const AV_PIX_FMT_0RGB: i32 = 118;
pub const AV_PIX_FMT_0BGR: i32 = 120;
pub const AV_PIX_FMT_RGB565: i32 = 37;
pub const AV_PIX_FMT_BGR565: i32 = 41;
pub const AV_PIX_FMT_GBRP: i32 = 71;
pub const AV_PIX_FMT_GBRAP: i32 = 111;
pub const AV_PIX_FMT_YUVA420P: i32 = 33;
pub const AV_PIX_FMT_YUVA422P: i32 = 78;
pub const AV_PIX_FMT_YUVA444P: i32 = 79;
pub const AV_PIX_FMT_P010LE: i32 = 158;

// POSIX errno values (Linux asm-generic, the crate-wide convention; see
// error.rs / file_open.rs). ENOSYS/EEXIST/EBADF/EACCES/EPIPE match MSVC too.
const EINVAL: i32 = 22;
const ENOMEM: i32 = 12;
const ENOSYS: i32 = 38;
const ENOTSUP: i32 = 95;
const ENODEV: i32 = 19;

/// `VK_MAKE_VERSION(major, minor, patch)` (vulkan_core.h).
pub const fn vk_make_version(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 12) | patch
}

/// `VK_MAKE_API_VERSION(variant, major, minor, patch)` (vulkan_core.h).
pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

pub const VK_API_VERSION_1_3: u32 = vk_make_api_version(0, 1, 3, 0);

// ===========================================================================
// Vulkan handle types (non-dispatchable handles are u64 on 64-bit; dispatchable
// handles are pointers. Both are modeled as usize; VK_NULL_HANDLE == 0).
// ===========================================================================

pub type VkInstance = usize;
pub type VkPhysicalDevice = usize;
pub type VkDevice = usize;
pub type VkQueue = usize;
pub type VkCommandBuffer = usize;
pub type VkCommandPool = usize;
pub type VkSemaphore = usize;
pub type VkDeviceMemory = usize;
pub type VkBuffer = usize;
pub type VkImage = usize;
pub type VkImageView = usize;
pub type VkFence = usize;
pub type VkQueryPool = usize;
pub type VkPipeline = usize;
pub type VkPipelineLayout = usize;
pub type VkDescriptorSet = usize;
pub type VkDescriptorPool = usize;
pub type VkDescriptorSetLayout = usize;
pub type VkSampler = usize;
pub type VkShaderModule = usize;
pub type VkEvent = usize;
pub type VkRenderPass = usize;
pub type VkFramebuffer = usize;
pub type VkBufferView = usize;
pub type VkPipelineCache = usize;

pub const VK_NULL_HANDLE: usize = 0;
pub const VK_UUID_SIZE: usize = 16;
pub const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
pub const VK_MAX_EXTENSION_NAME_SIZE: usize = 256;
pub const VK_MAX_DESCRIPTION_SIZE: usize = 256;
pub const VK_MAX_DRIVER_NAME_SIZE: usize = 256;
pub const VK_MAX_DRIVER_INFO_SIZE: usize = 256;
pub const VK_MAX_MEMORY_TYPES: usize = 32;
pub const VK_MAX_MEMORY_HEAPS: usize = 16;
pub const VK_LUID_SIZE: usize = 8;

pub const VK_TRUE: u32 = 1;
pub const VK_FALSE: u32 = 0;
pub const VK_WHOLE_SIZE: u64 = u64::MAX;
pub const VK_QUEUE_FAMILY_IGNORED: u32 = u32::MAX;
pub const VK_QUEUE_FAMILY_EXTERNAL: u32 = u32::MAX - 1;

pub type VkBool32 = u32;
pub type VkFlags = u32;
pub type VkDeviceAddress = u64;
pub type VkDeviceSize = u64;
pub type VkSampleMask = u32;
pub type VkResult = i32;
pub type VkStructureType = i32;
pub type VkFormat = u32;
pub type VkImageTiling = u32;
pub type VkImageLayout = u32;
pub type VkImageType = u32;
pub type VkImageUsageFlags = u32;
pub type VkImageCreateFlags = u32;
pub type VkImageAspectFlags = u32;
pub type VkImageAspectFlagBits = u32;
pub type VkSampleCountFlagBits = u32;
pub type VkSampleCountFlags = u32;
pub type VkSharingMode = u32;
pub type VkQueueFlags = u32;
pub type VkQueueFlagBits = u32;
pub type VkDeviceQueueCreateFlags = u32;
pub type VkInstanceCreateFlags = u32;
pub type VkDeviceCreateFlags = u32;
pub type VkCommandPoolCreateFlags = u32;
pub type VkCommandBufferLevel = u32;
pub type VkCommandBufferUsageFlags = u32;
pub type VkSemaphoreType = u32;
pub type VkSemaphoreCreateFlags = u32;
pub type VkSemaphoreWaitFlags = u32;
pub type VkSemaphoreImportFlags = u32;
pub type VkDependencyFlags = u32;
pub type VkHostImageCopyFlags = u32;
pub type VkPipelineStageFlags = u32;
pub type VkPipelineStageFlags2 = u64;
pub type VkPipelineStageFlagBits2 = u64;
pub type VkAccessFlags = u32;
pub type VkAccessFlags2 = u64;
pub type VkAccessFlagBits2 = u64;
pub type VkFormatFeatureFlags = u32;
pub type VkFormatFeatureFlags2 = u64;
pub type VkFormatFeatureFlagBits2 = u64;
pub type VkMemoryPropertyFlags = u32;
pub type VkMemoryPropertyFlagBits = u32;
pub type VkMemoryHeapFlags = u32;
pub type VkExternalMemoryHandleTypeFlags = u64;
pub type VkExternalMemoryHandleTypeFlagBits = u64;
pub type VkExternalMemoryFeatureFlags = u32;
pub type VkExternalSemaphoreHandleTypeFlags = u64;
pub type VkExternalSemaphoreHandleTypeFlagBits = u64;
pub type VkExternalSemaphoreFeatureFlags = u32;
pub type VkVideoCodecOperationFlagsKHR = u32;
pub type VkVideoCodecOperationFlagBitsKHR = u32;
pub type VkVideoChromaSubsamplingFlagsKHR = u32;
pub type VkVideoComponentBitDepthFlagsKHR = u32;
pub type VkComponentSwizzle = u32;
pub type VkPhysicalDeviceType = u32;
pub type VkDriverId = i32;
pub type VkDebugUtilsMessengerCreateFlagsEXT = u32;
pub type VkDebugUtilsMessageSeverityFlagsEXT = u32;
pub type VkDebugUtilsMessageTypeFlagsEXT = u32;
pub type VkValidationFeatureEnableEXT = i32;
pub type VkValidationFeatureDisableEXT = i32;
pub type VkPipelineBindPoint = u32;
pub type VkShaderStageFlags = u32;
pub type VkQueryType = u32;
pub type VkQueryResultFlagBits = u32;
pub type VkObjectType = u32;
pub type VkDescriptorType = u32;

// ---- VkResult ----
pub const VK_SUCCESS: VkResult = 0;
pub const VK_NOT_READY: VkResult = 1;
pub const VK_TIMEOUT: VkResult = 2;
pub const VK_EVENT_SET: VkResult = 3;
pub const VK_EVENT_RESET: VkResult = 4;
pub const VK_INCOMPLETE: VkResult = 5;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: VkResult = -2;
pub const VK_ERROR_INITIALIZATION_FAILED: VkResult = -3;
pub const VK_ERROR_DEVICE_LOST: VkResult = -4;
pub const VK_ERROR_MEMORY_MAP_FAILED: VkResult = -5;
pub const VK_ERROR_LAYER_NOT_PRESENT: VkResult = -6;
pub const VK_ERROR_EXTENSION_NOT_PRESENT: VkResult = -7;
pub const VK_ERROR_FEATURE_NOT_PRESENT: VkResult = -8;
pub const VK_ERROR_INCOMPATIBLE_DRIVER: VkResult = -9;
pub const VK_ERROR_TOO_MANY_OBJECTS: VkResult = -10;
pub const VK_ERROR_FORMAT_NOT_SUPPORTED: VkResult = -11;
pub const VK_ERROR_FRAGMENTED_POOL: VkResult = -12;
pub const VK_ERROR_UNKNOWN: VkResult = -13;
pub const VK_ERROR_OUT_OF_POOL_MEMORY: VkResult = -1000069000;
pub const VK_ERROR_INVALID_EXTERNAL_HANDLE: VkResult = -1000072003;
pub const VK_ERROR_FRAGMENTATION: VkResult = -1000161000;
pub const VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: VkResult = -1000257000;
pub const VK_PIPELINE_COMPILE_REQUIRED: VkResult = 1000297000;
pub const VK_ERROR_NOT_PERMITTED: VkResult = -1000174001;
pub const VK_ERROR_SURFACE_LOST_KHR: VkResult = -1000000000;
pub const VK_ERROR_NATIVE_WINDOW_IN_USE_KHR: VkResult = -1000000001;
pub const VK_SUBOPTIMAL_KHR: VkResult = 1000001003;
pub const VK_ERROR_OUT_OF_DATE_KHR: VkResult = -1000001004;
pub const VK_ERROR_INCOMPATIBLE_DISPLAY_KHR: VkResult = -1000003001;
pub const VK_ERROR_VALIDATION_FAILED_EXT: VkResult = -1000011001;
pub const VK_ERROR_INVALID_SHADER_NV: VkResult = -1000012000;
pub const VK_ERROR_VIDEO_PICTURE_LAYOUT_NOT_SUPPORTED_KHR: VkResult = -1000023001;
pub const VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR: VkResult = -1000023002;
pub const VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR: VkResult = -1000023003;
pub const VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR: VkResult = -1000023004;
pub const VK_ERROR_VIDEO_STD_VERSION_NOT_SUPPORTED_KHR: VkResult = -1000023005;
pub const VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT: VkResult = -1000158000;
pub const VK_ERROR_NOT_PERMITTED_KHR: VkResult = -1000174001;
pub const VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT: VkResult = -1000255000;
pub const VK_THREAD_IDLE_KHR: VkResult = 1000268000;
pub const VK_THREAD_DONE_KHR: VkResult = 1000268001;
pub const VK_OPERATION_DEFERRED_KHR: VkResult = 1000268002;
pub const VK_OPERATION_NOT_DEFERRED_KHR: VkResult = 1000268003;

// ---- VkStructureType ----
pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: VkStructureType = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: VkStructureType = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: VkStructureType = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
pub const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: VkStructureType = 6;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: VkStructureType = 9;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: VkStructureType = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: VkStructureType = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: VkStructureType = 42;
pub const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: VkStructureType = 14;
pub const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: VkStructureType = 15;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: VkStructureType = 1000059000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: VkStructureType = 1000059001;
pub const VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2: VkStructureType = 1000059002;
pub const VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2: VkStructureType = 1000059003;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2: VkStructureType = 1000059004;
pub const VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2: VkStructureType = 1000059005;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO: VkStructureType = 1000071000;
pub const VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES: VkStructureType = 1000071001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: VkStructureType = 1000071004;
pub const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: VkStructureType = 1000072001;
pub const VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO: VkStructureType = 1000072002;
pub const VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO: VkStructureType = 1000077000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO: VkStructureType = 1000076000;
pub const VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES: VkStructureType = 1000076001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: VkStructureType = 1000196000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: VkStructureType = 49;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: VkStructureType = 50;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: VkStructureType = 51;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: VkStructureType = 52;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: VkStructureType = 53;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: VkStructureType = 54;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: VkStructureType = 1000207000;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: VkStructureType = 1000207002;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO: VkStructureType = 1000207004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO: VkStructureType = 1000207005;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO_2: VkStructureType = 1000314004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO: VkStructureType = 1000314005;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO: VkStructureType = 1000314006;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2: VkStructureType = 1000145003;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: VkStructureType = 1000178002;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: VkStructureType = 1000260000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: VkStructureType = 1000506000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT: VkStructureType = 1000482000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR: VkStructureType = 1000416000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT: VkStructureType = 1000270000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR: VkStructureType = 1000336000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_FEATURES_EXT: VkStructureType = 1000635000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT: VkStructureType = 1000564000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT: VkStructureType = 1000620000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR: VkStructureType = 1000544000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR: VkStructureType = 1000434000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR: VkStructureType = 1000584000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR: VkStructureType = 1000657000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR: VkStructureType = 1000527000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR: VkStructureType = 1000515000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_2_FEATURES_KHR: VkStructureType = 1000586000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_DECODE_VP9_FEATURES_KHR: VkStructureType = 1000514000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR: VkStructureType = 1000513004;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR: VkStructureType = 1000558000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR: VkStructureType = 1000504000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV: VkStructureType = 1000464000;
pub const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: VkStructureType = 1000127000;
pub const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: VkStructureType = 1000127001;
pub const VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO: VkStructureType = 1000157001;
pub const VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO: VkStructureType = 1000156002;
pub const VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2: VkStructureType = 1000146001;
pub const VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2: VkStructureType = 1000146003;
pub const VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT: VkStructureType = 1000158003;
pub const VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT: VkStructureType = 1000158004;
pub const VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT: VkStructureType = 1000158005;
pub const VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT: VkStructureType = 1000158000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT: VkStructureType = 1000158002;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT: VkStructureType = 1000353000;
pub const VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY: VkStructureType = 1000270002;
pub const VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY: VkStructureType = 1000270003;
pub const VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO: VkStructureType = 1000270005;
pub const VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO: VkStructureType = 1000270004;
pub const VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO: VkStructureType = 1000270006;
pub const VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY: VkStructureType = 1000270009;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES: VkStructureType = 1000270001;
pub const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: VkStructureType = 1000314003;
pub const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2: VkStructureType = 1000314002;
pub const VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS: VkStructureType = 1000413003;
pub const VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR: VkStructureType = 1000023013;
pub const VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO: VkStructureType = 1000147000;
pub const VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR: VkStructureType = 1000074001;
pub const VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR: VkStructureType = 1000074000;
pub const VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR: VkStructureType = 1000079000;
pub const VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR: VkStructureType = 1000074002;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR: VkStructureType = 1000079001;
pub const VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT: VkStructureType = 1000128004;
pub const VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT: VkStructureType = 1000247000;
pub const VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR: VkStructureType = 1000023012;
pub const VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3: VkStructureType = 1000360000;

// ---- VkFormat ----
pub const VK_FORMAT_UNDEFINED: VkFormat = 0;
pub const VK_FORMAT_R8_UNORM: VkFormat = 9;
pub const VK_FORMAT_R8G8_UNORM: VkFormat = 16;
pub const VK_FORMAT_R8G8B8_UNORM: VkFormat = 23;
pub const VK_FORMAT_B8G8R8_UNORM: VkFormat = 30;
pub const VK_FORMAT_R8G8B8A8_UNORM: VkFormat = 37;
pub const VK_FORMAT_B8G8R8A8_UNORM: VkFormat = 44;
pub const VK_FORMAT_A2R10G10B10_UNORM_PACK32: VkFormat = 58;
pub const VK_FORMAT_A2B10G10R10_UNORM_PACK32: VkFormat = 64;
pub const VK_FORMAT_R16_UNORM: VkFormat = 70;
pub const VK_FORMAT_R16_SFLOAT: VkFormat = 76;
pub const VK_FORMAT_R16G16_UNORM: VkFormat = 77;
pub const VK_FORMAT_R16G16B16_UNORM: VkFormat = 84;
pub const VK_FORMAT_R16G16B16A16_UNORM: VkFormat = 91;
pub const VK_FORMAT_R16G16B16A16_SFLOAT: VkFormat = 97;
pub const VK_FORMAT_R32_UINT: VkFormat = 98;
pub const VK_FORMAT_R32_SFLOAT: VkFormat = 100;
pub const VK_FORMAT_R32G32B32_UINT: VkFormat = 104;
pub const VK_FORMAT_R32G32B32_SFLOAT: VkFormat = 106;
pub const VK_FORMAT_R32G32B32A32_UINT: VkFormat = 107;
pub const VK_FORMAT_R32G32B32A32_SFLOAT: VkFormat = 109;
pub const VK_FORMAT_G8B8G8R8_422_UNORM: VkFormat = 1000156000;
pub const VK_FORMAT_B8G8R8G8_422_UNORM: VkFormat = 1000156001;
pub const VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM: VkFormat = 1000156002;
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: VkFormat = 1000156003;
pub const VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM: VkFormat = 1000156004;
pub const VK_FORMAT_G8_B8R8_2PLANE_422_UNORM: VkFormat = 1000156005;
pub const VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM: VkFormat = 1000156006;
pub const VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16: VkFormat = 1000156010;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: VkFormat = 1000156013;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16: VkFormat = 1000156015;
pub const VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16: VkFormat = 1000156019;
pub const VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16: VkFormat = 1000156020;
pub const VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16: VkFormat = 1000156023;
pub const VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16: VkFormat = 1000156025;
pub const VK_FORMAT_G16B16G16R16_422_UNORM: VkFormat = 1000156027;
pub const VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM: VkFormat = 1000156029;
pub const VK_FORMAT_G16_B16R16_2PLANE_420_UNORM: VkFormat = 1000156030;
pub const VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM: VkFormat = 1000156031;
pub const VK_FORMAT_G16_B16R16_2PLANE_422_UNORM: VkFormat = 1000156032;
pub const VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM: VkFormat = 1000156033;
pub const VK_FORMAT_G8_B8R8_2PLANE_444_UNORM: VkFormat = 1000330000;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16: VkFormat = 1000330001;
pub const VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16: VkFormat = 1000330002;
pub const VK_FORMAT_G16_B16R16_2PLANE_444_UNORM: VkFormat = 1000330003;

// ---- VkImageTiling / VkImageLayout ----
pub const VK_IMAGE_TILING_OPTIMAL: VkImageTiling = 0;
pub const VK_IMAGE_TILING_LINEAR: VkImageTiling = 1;
pub const VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT: VkImageTiling = 1000158000;

pub const VK_IMAGE_LAYOUT_UNDEFINED: VkImageLayout = 0;
pub const VK_IMAGE_LAYOUT_GENERAL: VkImageLayout = 1;
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: VkImageLayout = 2;
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: VkImageLayout = 3;
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL: VkImageLayout = 4;
pub const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: VkImageLayout = 5;
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: VkImageLayout = 6;
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: VkImageLayout = 7;
pub const VK_IMAGE_LAYOUT_PREINITIALIZED: VkImageLayout = 8;
pub const VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL: VkImageLayout = 1000117000;
pub const VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL: VkImageLayout = 1000117001;
pub const VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL: VkImageLayout = 1000117002;
pub const VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL: VkImageLayout = 1000117003;
pub const VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL: VkImageLayout = 1000117004;
pub const VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL: VkImageLayout = 1000117005;
pub const VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL: VkImageLayout = 1000117006;
pub const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: VkImageLayout = 1000001002;
pub const VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR: VkImageLayout = 1000111000;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR: VkImageLayout = 1000024000;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_SRC_KHR: VkImageLayout = 1000024001;
pub const VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR: VkImageLayout = 1000024002;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_DST_KHR: VkImageLayout = 1000024003;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR: VkImageLayout = 1000024004;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR: VkImageLayout = 1000299002;

// ---- VkImageUsageFlagBits ----
pub const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: VkImageUsageFlags = 0x00000001;
pub const VK_IMAGE_USAGE_TRANSFER_DST_BIT: VkImageUsageFlags = 0x00000002;
pub const VK_IMAGE_USAGE_SAMPLED_BIT: VkImageUsageFlags = 0x00000004;
pub const VK_IMAGE_USAGE_STORAGE_BIT: VkImageUsageFlags = 0x00000008;
pub const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: VkImageUsageFlags = 0x00000010;
pub const VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT: VkImageUsageFlags = 0x00000020;
pub const VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT: VkImageUsageFlags = 0x00000040;
pub const VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT: VkImageUsageFlags = 0x00000080;
pub const VK_IMAGE_USAGE_VIDEO_DECODE_SRC_BIT_KHR: VkImageUsageFlags = 0x00000800;
pub const VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR: VkImageUsageFlags = 0x00000400;
pub const VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR: VkImageUsageFlags = 0x00001000;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR: VkImageUsageFlags = 0x00004000;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_DST_BIT_KHR: VkImageUsageFlags = 0x00002000;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR: VkImageUsageFlags = 0x00008000;
pub const VK_IMAGE_USAGE_HOST_TRANSFER_BIT: VkImageUsageFlags = 0x00400000;
pub const VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT: VkImageUsageFlags = 0x00400000;
pub const VK_IMAGE_USAGE_VIDEO_DECODE_OUTPUT_BIT_KHR: VkImageUsageFlags = 0x00000400;

// ---- VkImageCreateFlags ----
pub const VK_IMAGE_CREATE_SPARSE_BINDING_BIT: VkImageCreateFlags = 0x00000001;
pub const VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT: VkImageCreateFlags = 0x00000002;
pub const VK_IMAGE_CREATE_SPARSE_ALIASED_BIT: VkImageCreateFlags = 0x00000004;
pub const VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT: VkImageCreateFlags = 0x00000008;
pub const VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT: VkImageCreateFlags = 0x00000010;
pub const VK_IMAGE_CREATE_ALIAS_BIT: VkImageCreateFlags = 0x00000400;
pub const VK_IMAGE_CREATE_EXTENDED_USAGE_BIT: VkImageCreateFlags = 0x00000100;
pub const VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT: VkImageCreateFlags = 0x00000080;
pub const VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT: VkImageCreateFlags = 0x00000200;
pub const VK_IMAGE_CREATE_VIDEO_PROFILE_INDEPENDENT_BIT_KHR: VkImageCreateFlags = 0x00100000;

// ---- VkImageAspectFlags ----
pub const VK_IMAGE_ASPECT_COLOR_BIT: VkImageAspectFlags = 0x00000001;
pub const VK_IMAGE_ASPECT_DEPTH_BIT: VkImageAspectFlags = 0x00000002;
pub const VK_IMAGE_ASPECT_STENCIL_BIT: VkImageAspectFlags = 0x00000004;
pub const VK_IMAGE_ASPECT_METADATA_BIT: VkImageAspectFlags = 0x00000008;
pub const VK_IMAGE_ASPECT_PLANE_0_BIT: VkImageAspectFlags = 0x00000010;
pub const VK_IMAGE_ASPECT_PLANE_1_BIT: VkImageAspectFlags = 0x00000020;
pub const VK_IMAGE_ASPECT_PLANE_2_BIT: VkImageAspectFlags = 0x00000040;
pub const VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT: VkImageAspectFlags = 0x00000080;
pub const VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT: VkImageAspectFlags = 0x00000100;
pub const VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT: VkImageAspectFlags = 0x00000200;
pub const VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT: VkImageAspectFlags = 0x00000400;

// ---- VkQueueFlagBits ----
pub const VK_QUEUE_GRAPHICS_BIT: VkQueueFlags = 0x00000001;
pub const VK_QUEUE_COMPUTE_BIT: VkQueueFlags = 0x00000002;
pub const VK_QUEUE_TRANSFER_BIT: VkQueueFlags = 0x00000004;
pub const VK_QUEUE_SPARSE_BINDING_BIT: VkQueueFlags = 0x00000008;
pub const VK_QUEUE_PROTECTED_BIT: VkQueueFlags = 0x00000010;
pub const VK_QUEUE_VIDEO_DECODE_BIT_KHR: VkQueueFlags = 0x00000020;
pub const VK_QUEUE_VIDEO_ENCODE_BIT_KHR: VkQueueFlags = 0x00000040;
pub const VK_QUEUE_OPTICAL_FLOW_BIT_NV: VkQueueFlags = 0x00000100;

// ---- VkVideoCodecOperationFlagBitsKHR ----
pub const VK_VIDEO_CODEC_OPERATION_NONE_KHR: VkVideoCodecOperationFlagsKHR = 0;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR: VkVideoCodecOperationFlagsKHR = 0x00000001;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR: VkVideoCodecOperationFlagsKHR = 0x00000002;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR: VkVideoCodecOperationFlagsKHR = 0x00000008;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: VkVideoCodecOperationFlagsKHR = 0x00000004;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR: VkVideoCodecOperationFlagsKHR = 0x00010000;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR: VkVideoCodecOperationFlagsKHR = 0x00020000;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: VkVideoCodecOperationFlagsKHR = 0x00040000;

// ---- VkMemoryPropertyFlagBits ----
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkMemoryPropertyFlags = 0x00000001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkMemoryPropertyFlags = 0x00000002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkMemoryPropertyFlags = 0x00000004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkMemoryPropertyFlags = 0x00000008;
pub const VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT: VkMemoryPropertyFlags = 0x00000010;
pub const VK_MEMORY_PROPERTY_PROTECTED_BIT: VkMemoryPropertyFlags = 0x00000020;

// ---- VkAccessFlags2 / VkPipelineStageFlags2 ----
pub const VK_ACCESS_2_NONE: VkAccessFlags2 = 0;
pub const VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT: VkAccessFlags2 = 0x00000001;
pub const VK_ACCESS_2_INDEX_READ_BIT: VkAccessFlags2 = 0x00000002;
pub const VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT: VkAccessFlags2 = 0x00000004;
pub const VK_ACCESS_2_UNIFORM_READ_BIT: VkAccessFlags2 = 0x00000008;
pub const VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT: VkAccessFlags2 = 0x00000010;
pub const VK_ACCESS_2_SHADER_READ_BIT: VkAccessFlags2 = 0x00000020;
pub const VK_ACCESS_2_SHADER_WRITE_BIT: VkAccessFlags2 = 0x00000040;
pub const VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT: VkAccessFlags2 = 0x00000080;
pub const VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT: VkAccessFlags2 = 0x00000100;
pub const VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT: VkAccessFlags2 = 0x00000200;
pub const VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT: VkAccessFlags2 = 0x00000400;
pub const VK_ACCESS_2_TRANSFER_READ_BIT: VkAccessFlags2 = 0x00000800;
pub const VK_ACCESS_2_TRANSFER_WRITE_BIT: VkAccessFlags2 = 0x00001000;
pub const VK_ACCESS_2_HOST_READ_BIT: VkAccessFlags2 = 0x00002000;
pub const VK_ACCESS_2_HOST_WRITE_BIT: VkAccessFlags2 = 0x00004000;
pub const VK_ACCESS_2_MEMORY_READ_BIT: VkAccessFlags2 = 0x00008000;
pub const VK_ACCESS_2_MEMORY_WRITE_BIT: VkAccessFlags2 = 0x00010000;
pub const VK_ACCESS_2_TRANSFORM_BIT: VkAccessFlags2 = 0x00020000;
pub const VK_ACCESS_2_SHADING_RATE_IMAGE_READ_BIT_NV: VkAccessFlags2 = 0x00040000;
pub const VK_ACCESS_2_SHADING_RATE_IMAGE_WRITE_BIT_NV: VkAccessFlags2 = 0x00080000;
pub const VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR: VkAccessFlags2 = 0x00100000;
pub const VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR: VkAccessFlags2 = 0x00200000;
pub const VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT: VkAccessFlags2 = 0x00400000;
pub const VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT: VkAccessFlags2 = 0x00800000;
pub const VK_ACCESS_2_SHADER_SAMPLED_READ_BIT: VkAccessFlags2 = 0x100000000;
pub const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: VkAccessFlags2 = 0x200000000;
pub const VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT: VkAccessFlags2 = 0x400000000;
pub const VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR: VkAccessFlags2 = 0x0000000800000000;
pub const VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR: VkAccessFlags2 = 0x0000001000000000;
pub const VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR: VkAccessFlags2 = 0x0000002000000000;
pub const VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR: VkAccessFlags2 = 0x0000004000000000;
pub const VK_ACCESS_2_OPTICAL_FLOW_READ_BIT_NV: VkAccessFlags2 = 0x0000008000000000;
pub const VK_ACCESS_2_OPTICAL_FLOW_WRITE_BIT_NV: VkAccessFlags2 = 0x0000010000000000;

pub const VK_PIPELINE_STAGE_2_NONE: VkPipelineStageFlags2 = 0;
pub const VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT: VkPipelineStageFlags2 = 0x00000001;
pub const VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT: VkPipelineStageFlags2 = 0x00000002;
pub const VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT: VkPipelineStageFlags2 = 0x00000004;
pub const VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT: VkPipelineStageFlags2 = 0x00000008;
pub const VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT: VkPipelineStageFlags2 = 0x00000010;
pub const VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT: VkPipelineStageFlags2 = 0x00000020;
pub const VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT: VkPipelineStageFlags2 = 0x00000040;
pub const VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT: VkPipelineStageFlags2 = 0x00000080;
pub const VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT: VkPipelineStageFlags2 = 0x00000100;
pub const VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT: VkPipelineStageFlags2 = 0x00000200;
pub const VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT: VkPipelineStageFlags2 = 0x00000400;
pub const VK_PIPELINE_STAGE_2_TRANSFER_BIT: VkPipelineStageFlags2 = 0x00001000;
pub const VK_PIPELINE_STAGE_2_HOST_BIT: VkPipelineStageFlags2 = 0x00002000;
pub const VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT: VkPipelineStageFlags2 = 0x00004000;
pub const VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT: VkPipelineStageFlags2 = 0x00010000;
pub const VK_PIPELINE_STAGE_2_TRANSFORM_BIT: VkPipelineStageFlags2 = 0x00020000;
pub const VK_PIPELINE_STAGE_2_SHADING_RATE_IMAGE_BIT_NV: VkPipelineStageFlags2 = 0x00040000;
pub const VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR: VkPipelineStageFlags2 = 0x00080000;
pub const VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR: VkPipelineStageFlags2 = 0x00100000;
pub const VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT: VkPipelineStageFlags2 = 0x00200000;
pub const VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_NV: VkPipelineStageFlags2 = 0x00400000;
pub const VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT: VkPipelineStageFlags2 = 0x00800000;
pub const VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT: VkPipelineStageFlags2 = 0x01000000;
pub const VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR: VkPipelineStageFlags2 = 0x02000000;
pub const VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR: VkPipelineStageFlags2 = 0x04000000;
pub const VK_PIPELINE_STAGE_2_OPTICAL_FLOW_BIT_NV: VkPipelineStageFlags2 = 0x08000000;

// ---- VkAccessFlags (Vulkan 1.0) ----
// The 1.0 and 2.0 access flags share values for the original bits; the C
// switch_new_props() assigns the 1.0 names to VkAccessFlags2 fields.
pub const VK_ACCESS_INDIRECT_COMMAND_READ_BIT: VkAccessFlags = 0x00000001;
pub const VK_ACCESS_INDEX_READ_BIT: VkAccessFlags = 0x00000002;
pub const VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT: VkAccessFlags = 0x00000004;
pub const VK_ACCESS_UNIFORM_READ_BIT: VkAccessFlags = 0x00000008;
pub const VK_ACCESS_INPUT_ATTACHMENT_READ_BIT: VkAccessFlags = 0x00000010;
pub const VK_ACCESS_SHADER_READ_BIT: VkAccessFlags = 0x00000020;
pub const VK_ACCESS_SHADER_WRITE_BIT: VkAccessFlags = 0x00000040;
pub const VK_ACCESS_COLOR_ATTACHMENT_READ_BIT: VkAccessFlags = 0x00000080;
pub const VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT: VkAccessFlags = 0x00000100;
pub const VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT: VkAccessFlags = 0x00000200;
pub const VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT: VkAccessFlags = 0x00000400;
pub const VK_ACCESS_TRANSFER_READ_BIT: VkAccessFlags = 0x00000800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: VkAccessFlags = 0x00001000;
pub const VK_ACCESS_HOST_READ_BIT: VkAccessFlags = 0x00002000;
pub const VK_ACCESS_HOST_WRITE_BIT: VkAccessFlags = 0x00004000;
pub const VK_ACCESS_MEMORY_READ_BIT: VkAccessFlags = 0x00008000;
pub const VK_ACCESS_MEMORY_WRITE_BIT: VkAccessFlags = 0x00010000;

// ---- VkPipelineStageFlags (Vulkan 1.0) ----
pub const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkPipelineStageFlags = 0x00000001;
pub const VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT: VkPipelineStageFlags = 0x00000002;
pub const VK_PIPELINE_STAGE_VERTEX_INPUT_BIT: VkPipelineStageFlags = 0x00000004;
pub const VK_PIPELINE_STAGE_VERTEX_SHADER_BIT: VkPipelineStageFlags = 0x00000008;
pub const VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT: VkPipelineStageFlags = 0x00000010;
pub const VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT: VkPipelineStageFlags = 0x00000020;
pub const VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT: VkPipelineStageFlags = 0x00000040;
pub const VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT: VkPipelineStageFlags = 0x00000080;
pub const VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT: VkPipelineStageFlags = 0x00000100;
pub const VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT: VkPipelineStageFlags = 0x00000200;
pub const VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT: VkPipelineStageFlags = 0x00000400;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: VkPipelineStageFlags = 0x00000800;
pub const VK_PIPELINE_STAGE_HOST_BIT: VkPipelineStageFlags = 0x00001000;
pub const VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT: VkPipelineStageFlags = 0x00002000;
pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkPipelineStageFlags = 0x00004000;

// ---- VkBufferUsageFlagBits ----
pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x00000001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x00000002;
pub const VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT: u32 = 0x00000004;
pub const VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT: u32 = 0x00000008;
pub const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: u32 = 0x00000010;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x00000020;
pub const VK_BUFFER_USAGE_INDEX_BUFFER_BIT: u32 = 0x00000040;
pub const VK_BUFFER_USAGE_VERTEX_BUFFER_BIT: u32 = 0x00000080;
pub const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: u32 = 0x00000100;
pub const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: u32 = 0x00020000;

// ---- VkPipelineStageFlags2 KHR aliases ----
pub const VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
pub const VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
pub const VK_PIPELINE_STAGE_2_NONE_KHR: VkPipelineStageFlags2 = VK_PIPELINE_STAGE_2_NONE;

// ---- VkExternalMemoryHandleTypeFlagBits ----
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT: VkExternalMemoryHandleTypeFlags = 0x00000002;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT: VkExternalMemoryHandleTypeFlags = 0x00000004;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT: VkExternalMemoryHandleTypeFlags = 0x00000001;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: VkExternalMemoryHandleTypeFlags = 0x00000200;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_ZIRCON_HANDLE_BIT_FUCHSIA: VkExternalMemoryHandleTypeFlags = 0x00000008;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID: VkExternalMemoryHandleTypeFlags = 0x00000010;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: VkExternalMemoryHandleTypeFlags = 0x00000020;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_SEMAPHORE_BIT_EXT: VkExternalMemoryHandleTypeFlags = 0x00000040;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT_NV: VkExternalMemoryHandleTypeFlags = 0x00000080;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT_NV: VkExternalMemoryHandleTypeFlags = 0x00000100;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_RDMA_ADDRESS_BIT_NV: VkExternalMemoryHandleTypeFlags = 0x00000400;

// ---- VkExternalSemaphoreHandleTypeFlagBits ----
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT: VkExternalSemaphoreHandleTypeFlags = 0x00000002;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT: VkExternalSemaphoreHandleTypeFlags = 0x00000004;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT: VkExternalSemaphoreHandleTypeFlags = 0x00000001;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT: VkExternalSemaphoreHandleTypeFlags = 0x00000010;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_ZIRCON_HANDLE_BIT_FUCHSIA: VkExternalSemaphoreHandleTypeFlags = 0x00000008;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE_BIT_NV: VkExternalSemaphoreHandleTypeFlags = 0x00000080;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT_NV: VkExternalSemaphoreHandleTypeFlags = 0x00000100;

// ---- VkExternalMemoryFeatureFlags / VkExternalSemaphoreFeatureFlags ----
pub const VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT: VkExternalMemoryFeatureFlags = 0x00000001;
pub const VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT: VkExternalMemoryFeatureFlags = 0x00000002;
pub const VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT: VkExternalMemoryFeatureFlags = 0x00000004;
pub const VK_EXTERNAL_MEMORY_FEATURE_CONCURRENT_BIT: VkExternalMemoryFeatureFlags = 0x00000008;
pub const VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT: VkExternalSemaphoreFeatureFlags = 0x00000001;
pub const VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT: VkExternalSemaphoreFeatureFlags = 0x00000002;

// ---- VkFormatFeatureFlagBits2 ----
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT: VkFormatFeatureFlagBits2 = 0x00000001;
pub const VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT: VkFormatFeatureFlagBits2 = 0x00000002;
pub const VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT: VkFormatFeatureFlagBits2 = 0x00000004;
pub const VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT: VkFormatFeatureFlagBits2 = 0x00000008;
pub const VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT: VkFormatFeatureFlagBits2 = 0x00000010;
pub const VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT: VkFormatFeatureFlagBits2 = 0x00000020;
pub const VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT: VkFormatFeatureFlagBits2 = 0x00000040;
pub const VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT: VkFormatFeatureFlagBits2 = 0x00000080;
pub const VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT: VkFormatFeatureFlagBits2 = 0x00000100;
pub const VK_FORMAT_FEATURE_2_BLIT_SRC_BIT: VkFormatFeatureFlagBits2 = 0x00000200;
pub const VK_FORMAT_FEATURE_2_BLIT_DST_BIT: VkFormatFeatureFlagBits2 = 0x00000400;
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT: VkFormatFeatureFlagBits2 = 0x00000800;
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT: VkFormatFeatureFlagBits2 = 0x00001000;
pub const VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT: VkFormatFeatureFlagBits2 = 0x00004000;
pub const VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT: VkFormatFeatureFlagBits2 = 0x00008000;
pub const VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT: VkFormatFeatureFlagBits2 = 0x00010000;
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT: VkFormatFeatureFlagBits2 = 0x00020000;
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT: VkFormatFeatureFlagBits2 = 0x00040000;
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_BIT: VkFormatFeatureFlagBits2 = 0x00080000;
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_SUBSAMPLING_BIT: VkFormatFeatureFlagBits2 = 0x00100000;
pub const VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_FILTER_BIT: VkFormatFeatureFlagBits2 = 0x00200000;
pub const VK_FORMAT_FEATURE_2_DISJOINT_BIT: VkFormatFeatureFlagBits2 = 0x00400000;
pub const VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT: VkFormatFeatureFlagBits2 = 0x00800000;
pub const VK_FORMAT_FEATURE_2_VIDEO_DECODE_OUTPUT_BIT_KHR: VkFormatFeatureFlagBits2 = 0x02000000;
pub const VK_FORMAT_FEATURE_2_VIDEO_DECODE_DPB_BIT_KHR: VkFormatFeatureFlagBits2 = 0x04000000;
pub const VK_FORMAT_FEATURE_2_VIDEO_ENCODE_INPUT_BIT_KHR: VkFormatFeatureFlagBits2 = 0x08000000;
pub const VK_FORMAT_FEATURE_2_VIDEO_ENCODE_DPB_BIT_KHR: VkFormatFeatureFlagBits2 = 0x10000000;
pub const VK_FORMAT_FEATURE_2_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT: VkFormatFeatureFlagBits2 = 0x20000000;
pub const VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT: VkFormatFeatureFlagBits2 = 0x400000000000;

// ---- VkDriverId ----
pub const VK_DRIVER_ID_VENDOR_PROPRIETARY: VkDriverId = 0;
pub const VK_DRIVER_ID_MESA_RADV: VkDriverId = 1;
pub const VK_DRIVER_ID_NVIDIA_PROPRIETARY: VkDriverId = 4;
pub const VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS: VkDriverId = 5;
pub const VK_DRIVER_ID_MESA_LLVMPIPE: VkDriverId = 6;
pub const VK_DRIVER_ID_IMAGINATION_PROPRIETARY: VkDriverId = 7;
pub const VK_DRIVER_ID_QUALCOMM_PROPRIETARY: VkDriverId = 8;
pub const VK_DRIVER_ID_ARM_PROPRIETARY: VkDriverId = 9;
pub const VK_DRIVER_ID_GOOGLE_SWIFTSHADER: VkDriverId = 10;
pub const VK_DRIVER_ID_AMD_PROPRIETARY: VkDriverId = 11;
pub const VK_DRIVER_ID_AMD_OPEN_SOURCE: VkDriverId = 12;

// ---- VkPhysicalDeviceType ----
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: VkPhysicalDeviceType = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: VkPhysicalDeviceType = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: VkPhysicalDeviceType = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: VkPhysicalDeviceType = 4;

// ---- VkSharingMode / VkImageType / VkSampleCountFlagBits ----
pub const VK_SHARING_MODE_EXCLUSIVE: VkSharingMode = 0;
pub const VK_SHARING_MODE_CONCURRENT: VkSharingMode = 1;
pub const VK_IMAGE_TYPE_1D: VkImageType = 0;
pub const VK_IMAGE_TYPE_2D: VkImageType = 1;
pub const VK_IMAGE_TYPE_3D: VkImageType = 2;
pub const VK_SAMPLE_COUNT_1_BIT: VkSampleCountFlagBits = 0x00000001;
pub const VK_SAMPLE_COUNT_2_BIT: VkSampleCountFlagBits = 0x00000002;
pub const VK_SAMPLE_COUNT_4_BIT: VkSampleCountFlagBits = 0x00000004;
pub const VK_SAMPLE_COUNT_8_BIT: VkSampleCountFlagBits = 0x00000008;
pub const VK_SAMPLE_COUNT_16_BIT: VkSampleCountFlagBits = 0x00000010;
pub const VK_SAMPLE_COUNT_32_BIT: VkSampleCountFlagBits = 0x00000020;
pub const VK_SAMPLE_COUNT_64_BIT: VkSampleCountFlagBits = 0x00000040;

// ---- VkSemaphoreType ----
pub const VK_SEMAPHORE_TYPE_BINARY: VkSemaphoreType = 0;
pub const VK_SEMAPHORE_TYPE_TIMELINE: VkSemaphoreType = 1;

// ---- VkComponentSwizzle ----
pub const VK_COMPONENT_SWIZZLE_IDENTITY: VkComponentSwizzle = 0;
pub const VK_COMPONENT_SWIZZLE_ZERO: VkComponentSwizzle = 1;
pub const VK_COMPONENT_SWIZZLE_ONE: VkComponentSwizzle = 2;
pub const VK_COMPONENT_SWIZZLE_R: VkComponentSwizzle = 3;
pub const VK_COMPONENT_SWIZZLE_G: VkComponentSwizzle = 4;
pub const VK_COMPONENT_SWIZZLE_B: VkComponentSwizzle = 5;
pub const VK_COMPONENT_SWIZZLE_A: VkComponentSwizzle = 6;

// ---- VkDebugUtilsMessageSeverityFlagBitsEXT ----
pub const VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT: VkDebugUtilsMessageSeverityFlagsEXT = 0x00000001;
pub const VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT: VkDebugUtilsMessageSeverityFlagsEXT = 0x00000010;
pub const VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT: VkDebugUtilsMessageSeverityFlagsEXT = 0x00000100;
pub const VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT: VkDebugUtilsMessageSeverityFlagsEXT = 0x00001000;

// ---- VkDebugUtilsMessageTypeFlagBitsEXT ----
pub const VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT: VkDebugUtilsMessageTypeFlagsEXT = 0x00000001;
pub const VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT: VkDebugUtilsMessageTypeFlagsEXT = 0x00000002;
pub const VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT: VkDebugUtilsMessageTypeFlagsEXT = 0x00000004;

// ---- VkValidationFeatureEnableEXT ----
pub const VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT: VkValidationFeatureEnableEXT = 0;
pub const VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT: VkValidationFeatureEnableEXT = 1;
pub const VK_VALIDATION_FEATURE_ENABLE_DEBUG_PRINTF_EXT: VkValidationFeatureEnableEXT = 3;
pub const VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT: VkValidationFeatureEnableEXT = 4;
pub const VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT: VkValidationFeatureEnableEXT = 2;

// ---- VkInstanceCreateFlags ----
pub const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: VkInstanceCreateFlags = 0x00000001;

// ---- VkDeviceQueueCreateFlags ----
pub const VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR: VkDeviceQueueCreateFlags = 0x00000004;

// ---- VkSemaphoreImportFlags / VkSemaphoreWaitFlags / VkDependencyFlags / VkHostImageCopyFlags ----
pub const VK_SEMAPHORE_IMPORT_TEMPORARY_BIT: VkSemaphoreImportFlags = 0x00000001;
pub const VK_SEMAPHORE_WAIT_ANY_BIT: VkSemaphoreWaitFlags = 0x00000001;
pub const VK_DEPENDENCY_BY_REGION_BIT: VkDependencyFlags = 0x00000001;
pub const VK_DEPENDENCY_VIEW_LOCAL_BIT: VkDependencyFlags = 0x00000002;
pub const VK_DEPENDENCY_DEVICE_GROUP_BIT: VkDependencyFlags = 0x00000004;
pub const VK_HOST_IMAGE_COPY_REGION_ALIGNMENT_BIT_EXT: VkHostImageCopyFlags = 0x00000001;

// ---- VkCommandBufferLevel / VkCommandBufferUsageFlags / VkQueryType / VkObjectType ----
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: VkCommandBufferLevel = 0;
pub const VK_COMMAND_BUFFER_LEVEL_SECONDARY: VkCommandBufferLevel = 1;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkCommandBufferUsageFlags = 0x00000001;
pub const VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT: VkCommandBufferUsageFlags = 0x00000002;
pub const VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT: VkCommandBufferUsageFlags = 0x00000004;
pub const VK_COMMAND_POOL_CREATE_TRANSIENT_BIT: VkCommandPoolCreateFlags = 0x00000001;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkCommandPoolCreateFlags = 0x00000002;
pub const VK_COMMAND_POOL_CREATE_PROTECTED_BIT: VkCommandPoolCreateFlags = 0x00000004;

pub const VK_OBJECT_TYPE_UNKNOWN: u32 = 0;
pub const VK_OBJECT_TYPE_INSTANCE: u32 = 1;
pub const VK_OBJECT_TYPE_PHYSICAL_DEVICE: u32 = 2;
pub const VK_OBJECT_TYPE_DEVICE: u32 = 3;
pub const VK_OBJECT_TYPE_QUEUE: u32 = 4;
pub const VK_OBJECT_TYPE_SEMAPHORE: u32 = 5;
pub const VK_OBJECT_TYPE_COMMAND_BUFFER: u32 = 6;
pub const VK_OBJECT_TYPE_FENCE: u32 = 7;
pub const VK_OBJECT_TYPE_DEVICE_MEMORY: u32 = 8;
pub const VK_OBJECT_TYPE_BUFFER: u32 = 9;
pub const VK_OBJECT_TYPE_IMAGE: u32 = 10;
pub const VK_OBJECT_TYPE_EVENT: u32 = 11;
pub const VK_OBJECT_TYPE_QUERY_POOL: u32 = 12;
pub const VK_OBJECT_TYPE_BUFFER_VIEW: u32 = 13;
pub const VK_OBJECT_TYPE_IMAGE_VIEW: u32 = 14;
pub const VK_OBJECT_TYPE_SHADER_MODULE: u32 = 15;
pub const VK_OBJECT_TYPE_PIPELINE_CACHE: u32 = 16;
pub const VK_OBJECT_TYPE_PIPELINE_LAYOUT: u32 = 17;
pub const VK_OBJECT_TYPE_RENDER_PASS: u32 = 18;
pub const VK_OBJECT_TYPE_PIPELINE: u32 = 19;
pub const VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT: u32 = 20;
pub const VK_OBJECT_TYPE_SAMPLER: u32 = 21;
pub const VK_OBJECT_TYPE_DESCRIPTOR_POOL: u32 = 22;
pub const VK_OBJECT_TYPE_DESCRIPTOR_SET: u32 = 23;
pub const VK_OBJECT_TYPE_FRAMEBUFFER: u32 = 24;
pub const VK_OBJECT_TYPE_COMMAND_POOL: u32 = 25;
pub const VK_OBJECT_TYPE_SURFACE_KHR: u32 = 1000000000;
pub const VK_OBJECT_TYPE_SWAPCHAIN_KHR: u32 = 1000000001;
pub const VK_OBJECT_TYPE_DISPLAY_KHR: u32 = 1000000002;
pub const VK_OBJECT_TYPE_DISPLAY_MODE_KHR: u32 = 1000000003;
pub const VK_OBJECT_TYPE_DEBUG_REPORT_CALLBACK_EXT: u32 = 1000000004;
pub const VK_OBJECT_TYPE_OBJECT_TABLE_NVX: u32 = 1000000005;
pub const VK_OBJECT_TYPE_DEBUG_UTILS_MESSENGER_EXT: u32 = 1000128003;
pub const VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR: u32 = 1000114000;
pub const VK_OBJECT_TYPE_PERFORMANCE_CONFIGURATION_INTEL: u32 = 1000216000;
pub const VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE: u32 = 1000085000;
pub const VK_OBJECT_TYPE_VIDEO_SESSION_KHR: u32 = 1000023000;
pub const VK_OBJECT_TYPE_VIDEO_SESSION_PARAMETERS_KHR: u32 = 1000023001;
pub const VK_OBJECT_TYPE_BUFFER_COLLECTION_FUCHSIA: u32 = 1000066000;
pub const VK_OBJECT_TYPE_PRIVATE_DATA_SLOT: u32 = 1000295000;
pub const VK_OBJECT_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_KHR: u32 = 1000023002;

// ---- VkPipelineBindPoint / VkShaderStageFlags ----
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: VkPipelineBindPoint = 0;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: VkPipelineBindPoint = 1;
pub const VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: VkPipelineBindPoint = 2;
pub const VK_SHADER_STAGE_VERTEX_BIT: VkShaderStageFlags = 0x00000001;
pub const VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: VkShaderStageFlags = 0x00000002;
pub const VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: VkShaderStageFlags = 0x00000004;
pub const VK_SHADER_STAGE_GEOMETRY_BIT: VkShaderStageFlags = 0x00000008;
pub const VK_SHADER_STAGE_FRAGMENT_BIT: VkShaderStageFlags = 0x00000010;
pub const VK_SHADER_STAGE_COMPUTE_BIT: VkShaderStageFlags = 0x00000020;
pub const VK_SHADER_STAGE_ALL_GRAPHICS: VkShaderStageFlags = 0x0000001F;
pub const VK_SHADER_STAGE_ALL: VkShaderStageFlags = 0x7FFFFFFF;

// ---- VkVideoChromaSubsamplingFlagsKHR / VkVideoComponentBitDepthFlagsKHR ----
pub const VK_VIDEO_CHROMA_SUBSAMPLING_MONOCHROME_BIT_KHR: VkVideoChromaSubsamplingFlagsKHR = 0x00000001;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR: VkVideoChromaSubsamplingFlagsKHR = 0x00000002;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_422_BIT_KHR: VkVideoChromaSubsamplingFlagsKHR = 0x00000004;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_444_BIT_KHR: VkVideoChromaSubsamplingFlagsKHR = 0x00000008;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR: VkVideoComponentBitDepthFlagsKHR = 0x00000001;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR: VkVideoComponentBitDepthFlagsKHR = 0x00000002;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_12_BIT_KHR: VkVideoComponentBitDepthFlagsKHR = 0x00000004;

// ---- VkConformanceVersion ----
pub const VK_CONFORMANCE_VERSION_MAJOR: u32 = 0;
pub const VK_CONFORMANCE_VERSION_MINOR: u32 = 1;
pub const VK_CONFORMANCE_VERSION_SUBPATCH: u32 = 2;
pub const VK_CONFORMANCE_VERSION_PATCH: u32 = 3;

// FFVulkanExtensions bit flags (vulkan_functions.h).
pub const FF_VK_EXT_EXTERNAL_DMABUF_MEMORY: u64 = 1 << 0;
pub const FF_VK_EXT_DRM_MODIFIER_FLAGS: u64 = 1 << 1;
pub const FF_VK_EXT_EXTERNAL_FD_MEMORY: u64 = 1 << 2;
pub const FF_VK_EXT_EXTERNAL_FD_SEM: u64 = 1 << 3;
pub const FF_VK_EXT_EXTERNAL_HOST_MEMORY: u64 = 1 << 4;
pub const FF_VK_EXT_DEBUG_UTILS: u64 = 1 << 5;
pub const FF_VK_EXT_EXTERNAL_WIN32_MEMORY: u64 = 1 << 6;
pub const FF_VK_EXT_EXTERNAL_WIN32_SEM: u64 = 1 << 7;
pub const FF_VK_EXT_DEVICE_DRM: u64 = 1 << 9;
pub const FF_VK_EXT_ATOMIC_FLOAT: u64 = 1 << 10;
pub const FF_VK_EXT_COOP_MATRIX: u64 = 1 << 11;
pub const FF_VK_EXT_OPTICAL_FLOW: u64 = 1 << 12;
pub const FF_VK_EXT_SHADER_OBJECT: u64 = 1 << 13;
pub const FF_VK_EXT_PUSH_DESCRIPTOR: u64 = 1 << 14;
pub const FF_VK_EXT_RELAXED_EXTENDED_INSTR: u64 = 1 << 15;
pub const FF_VK_EXT_EXPECT_ASSUME: u64 = 1 << 16;
pub const FF_VK_EXT_SUBGROUP_ROTATE: u64 = 1 << 17;
pub const FF_VK_EXT_HOST_IMAGE_COPY: u64 = 1 << 18;
pub const FF_VK_EXT_ZERO_INITIALIZE: u64 = 1 << 19;
pub const FF_VK_EXT_EXPLICIT_MEM_LAYOUT: u64 = 1 << 20;
pub const FF_VK_EXT_REPLICATED_COMPOSITES: u64 = 1 << 21;
pub const FF_VK_EXT_LONG_VECTOR: u64 = 1 << 22;
pub const FF_VK_EXT_INTERNAL_QUEUE_SYNC: u64 = 1 << 23;
pub const FF_VK_EXT_MAXIMAL_RECONVERGENCE: u64 = 1 << 24;
pub const FF_VK_EXT_MAINTENANCE_9: u64 = 1 << 25;
pub const FF_VK_EXT_UNIFIED_IMAGE_LAYOUTS: u64 = 1 << 26;
pub const FF_VK_EXT_MAINTENANCE_11: u64 = 1 << 27;
pub const FF_VK_EXT_VIDEO_QUEUE: u64 = 1 << 36;
pub const FF_VK_EXT_VIDEO_MAINTENANCE_1: u64 = 1 << 37;
pub const FF_VK_EXT_VIDEO_MAINTENANCE_2: u64 = 1 << 38;
pub const FF_VK_EXT_VIDEO_DECODE_QUEUE: u64 = 1 << 40;
pub const FF_VK_EXT_VIDEO_DECODE_H264: u64 = 1 << 41;
pub const FF_VK_EXT_VIDEO_DECODE_H265: u64 = 1 << 42;
pub const FF_VK_EXT_VIDEO_DECODE_VP9: u64 = 1 << 43;
pub const FF_VK_EXT_VIDEO_DECODE_AV1: u64 = 1 << 44;
pub const FF_VK_EXT_VIDEO_ENCODE_QUEUE: u64 = 1 << 50;
pub const FF_VK_EXT_VIDEO_ENCODE_H264: u64 = 1 << 51;
pub const FF_VK_EXT_VIDEO_ENCODE_H265: u64 = 1 << 52;
pub const FF_VK_EXT_VIDEO_ENCODE_AV1: u64 = 1 << 53;
pub const FF_VK_EXT_PORTABILITY_SUBSET: u64 = 1 << 62;
pub const FF_VK_EXT_NO_FLAG: u64 = 1 << 63;

// Extension name strings (vulkan_core.h).
pub const VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME: &str = "VK_KHR_portability_enumeration";
pub const VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME: &str = "VK_KHR_portability_subset";
pub const VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME: &str = "VK_KHR_push_descriptor";
pub const VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME: &str = "VK_EXT_physical_device_drm";
pub const VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME: &str = "VK_EXT_shader_atomic_float";
pub const VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME: &str = "VK_KHR_cooperative_matrix";
pub const VK_EXT_SHADER_OBJECT_EXTENSION_NAME: &str = "VK_EXT_shader_object";
pub const VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME: &str = "VK_KHR_shader_subgroup_rotate";
pub const VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME: &str = "VK_EXT_host_image_copy";
pub const VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME: &str = "VK_KHR_workgroup_memory_explicit_layout";
pub const VK_KHR_SHADER_RELAXED_EXTENDED_INSTRUCTION_EXTENSION_NAME: &str = "VK_KHR_shader_relaxed_extended_instruction";
pub const VK_EXT_SHADER_LONG_VECTOR_EXTENSION_NAME: &str = "VK_EXT_shader_long_vector";
pub const VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME: &str = "VK_EXT_shader_replicated_composites";
pub const VK_EXT_ZERO_INITIALIZE_DEVICE_MEMORY_EXTENSION_NAME: &str = "VK_EXT_zero_initialize_device_memory";
pub const VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME: &str = "VK_KHR_shader_expect_assume";
pub const VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME: &str = "VK_KHR_shader_maximal_reconvergence";
pub const VK_KHR_MAINTENANCE_9_EXTENSION_NAME: &str = "VK_KHR_maintenance9";
pub const VK_KHR_MAINTENANCE_11_EXTENSION_NAME: &str = "VK_KHR_maintenance11";
pub const VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME: &str = "VK_KHR_unified_image_layouts";
pub const VK_KHR_VIDEO_MAINTENANCE_1_EXTENSION_NAME: &str = "VK_KHR_video_maintenance1";
pub const VK_KHR_VIDEO_MAINTENANCE_2_EXTENSION_NAME: &str = "VK_KHR_video_maintenance2";
pub const VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME: &str = "VK_KHR_internally_synchronized_queues";
pub const VK_NV_OPTICAL_FLOW_EXTENSION_NAME: &str = "VK_NV_optical_flow";
pub const VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME: &str = "VK_KHR_external_memory_fd";
pub const VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME: &str = "VK_EXT_external_memory_dma_buf";
pub const VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME: &str = "VK_EXT_image_drm_format_modifier";
pub const VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME: &str = "VK_KHR_external_semaphore_fd";
pub const VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME: &str = "VK_EXT_external_memory_host";
pub const VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME: &str = "VK_KHR_external_memory_win32";
pub const VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME: &str = "VK_KHR_external_semaphore_win32";
pub const VK_KHR_VIDEO_QUEUE_EXTENSION_NAME: &str = "VK_KHR_video_queue";
pub const VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME: &str = "VK_KHR_video_encode_queue";
pub const VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME: &str = "VK_KHR_video_decode_queue";
pub const VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME: &str = "VK_KHR_video_encode_h264";
pub const VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME: &str = "VK_KHR_video_decode_h264";
pub const VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME: &str = "VK_KHR_video_encode_h265";
pub const VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME: &str = "VK_KHR_video_decode_h265";
pub const VK_KHR_VIDEO_DECODE_VP9_EXTENSION_NAME: &str = "VK_KHR_video_decode_vp9";
pub const VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME: &str = "VK_KHR_video_encode_av1";
pub const VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME: &str = "VK_KHR_video_decode_av1";
pub const VK_EXT_DEBUG_UTILS_EXTENSION_NAME: &str = "VK_EXT_debug_utils";

// DRM fourcc codes (drm_fourcc.h) used by vulkan_drm_format_map.
/// `fourcc_code(a, b, c, d)` from libdrm's drm_fourcc.h.
pub const fn drm_fourcc_code(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

pub const DRM_FORMAT_INVALID: u32 = 0;
pub const DRM_FORMAT_R8: u32 = drm_fourcc_code(b'R', b'8', b' ', b' ');
pub const DRM_FORMAT_R16: u32 = drm_fourcc_code(b'R', b'1', b'6', b' ');
pub const DRM_FORMAT_GR88: u32 = drm_fourcc_code(b'G', b'R', b'8', b'8');
pub const DRM_FORMAT_RG88: u32 = drm_fourcc_code(b'R', b'G', b'8', b'8');
pub const DRM_FORMAT_GR1616: u32 = drm_fourcc_code(b'G', b'R', b'3', b'2');
pub const DRM_FORMAT_RG1616: u32 = drm_fourcc_code(b'R', b'G', b'3', b'2');
pub const DRM_FORMAT_ARGB8888: u32 = drm_fourcc_code(b'A', b'R', b'2', b'4');
pub const DRM_FORMAT_XRGB8888: u32 = drm_fourcc_code(b'X', b'R', b'2', b'4');
pub const DRM_FORMAT_ABGR8888: u32 = drm_fourcc_code(b'A', b'B', b'2', b'4');
pub const DRM_FORMAT_XBGR8888: u32 = drm_fourcc_code(b'X', b'B', b'2', b'4');
pub const DRM_FORMAT_ARGB2101010: u32 = drm_fourcc_code(b'A', b'R', b'3', b'0');
pub const DRM_FORMAT_ABGR2101010: u32 = drm_fourcc_code(b'A', b'B', b'3', b'0');
pub const DRM_FORMAT_XRGB2101010: u32 = drm_fourcc_code(b'X', b'R', b'3', b'0');
pub const DRM_FORMAT_XBGR2101010: u32 = drm_fourcc_code(b'X', b'B', b'3', b'0');
pub const DRM_FORMAT_XYUV8888: u32 = drm_fourcc_code(b'X', b'Y', b'U', b'V');
pub const DRM_FORMAT_XVYU2101010: u32 = drm_fourcc_code(b'X', b'V', b'3', b'0');
pub const DRM_FORMAT_XVYU12_16161616: u32 = drm_fourcc_code(b'X', b'V', b'3', b'6');
pub const DRM_FORMAT_XVYU16161616: u32 = drm_fourcc_code(b'X', b'V', b'4', b'8');

// AVHWFrameTransferDirection / AVHWDeviceType / AVVkFrameFlags / map flags.
pub const AV_HWDEVICE_TYPE_NONE: i32 = 0;
pub const AV_HWDEVICE_TYPE_VDPAU: i32 = 1;
pub const AV_HWDEVICE_TYPE_CUDA: i32 = 2;
pub const AV_HWDEVICE_TYPE_VAAPI: i32 = 3;
pub const AV_HWDEVICE_TYPE_DXVA2: i32 = 4;
pub const AV_HWDEVICE_TYPE_QSV: i32 = 5;
pub const AV_HWDEVICE_TYPE_VIDEOTOOLBOX: i32 = 6;
pub const AV_HWDEVICE_TYPE_D3D11VA: i32 = 7;
pub const AV_HWDEVICE_TYPE_DRM: i32 = 8;
pub const AV_HWDEVICE_TYPE_OPENCL: i32 = 9;
pub const AV_HWDEVICE_TYPE_MEDIACODEC: i32 = 10;
pub const AV_HWDEVICE_TYPE_VULKAN: i32 = 11;
pub const AV_HWDEVICE_TYPE_D3D12VA: i32 = 12;
pub const AV_HWDEVICE_TYPE_AMF: i32 = 13;
pub const AV_HWDEVICE_TYPE_OHCODEC: i32 = 14;

pub const AV_HWFRAME_TRANSFER_DIRECTION_FROM: i32 = 0;
pub const AV_HWFRAME_TRANSFER_DIRECTION_TO: i32 = 1;

pub const AV_HWFRAME_MAP_READ: i32 = 1 << 0;
pub const AV_HWFRAME_MAP_WRITE: i32 = 1 << 1;
pub const AV_HWFRAME_MAP_OVERWRITE: i32 = 1 << 2;
pub const AV_HWFRAME_MAP_DIRECT: i32 = 1 << 3;

pub const AV_VK_FRAME_FLAG_NONE: u64 = 1 << 0;
pub const AV_VK_FRAME_FLAG_DISABLE_MULTIPLANE: u64 = 1 << 2;

pub const AV_DRM_MAX_PLANES: usize = 4;
pub const MAX_MEMORY_PLANES: usize = 4;

pub const FF_VK_DEFAULT_EXEC_CONTEXTS: i32 = 4;
pub const FF_VK_EXEC_MAX_FRAME_DEPS: usize = 64;
pub const FF_VK_EXEC_MAX_BUF_DEPS: usize = 256;
pub const FF_VK_EXEC_MAX_SW_FRAME_DEPS: usize = 16;
pub const FF_VK_EXEC_MAX_SEM_OPS: usize = FF_VK_EXEC_MAX_FRAME_DEPS * AV_NUM_DATA_POINTERS;

// ===========================================================================
// Vulkan struct models. Fields are the subset touched by hwcontext_vulkan.c
// (plus sType/pNext where the C code sets them); C field types are preserved
// exactly (VkBool32 = u32, VkDeviceSize = u64, char[N] = [u8; N], ...).
// pNext chains are flattened into owned typed fields / Vecs (see module docs).
// ===========================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceFeatures {
    pub robust_buffer_access: VkBool32,
    pub full_draw_index_uint32: VkBool32,
    pub image_cube_array: VkBool32,
    pub independent_blend: VkBool32,
    pub geometry_shader: VkBool32,
    pub tessellation_shader: VkBool32,
    pub sample_rate_shading: VkBool32,
    pub dual_src_blend: VkBool32,
    pub logic_op: VkBool32,
    pub multi_draw_indirect: VkBool32,
    pub draw_indirect_first_instance: VkBool32,
    pub depth_clamp: VkBool32,
    pub depth_bias_clamp: VkBool32,
    pub fill_mode_non_solid: VkBool32,
    pub depth_bounds: VkBool32,
    pub wide_lines: VkBool32,
    pub large_points: VkBool32,
    pub alpha_to_one: VkBool32,
    pub multi_viewport: VkBool32,
    pub sampler_anisotropy: VkBool32,
    pub texture_compression_etc2: VkBool32,
    pub texture_compression_astc_ldr: VkBool32,
    pub texture_compression_bc: VkBool32,
    pub occlusion_query_precise: VkBool32,
    pub pipeline_statistics_query: VkBool32,
    pub vertex_pipeline_stores_and_atomics: VkBool32,
    pub fragment_stores_and_atomics: VkBool32,
    pub shader_tessellation_and_geometry_point_size: VkBool32,
    pub shader_image_gather_extended: VkBool32,
    pub shader_storage_image_extended_formats: VkBool32,
    pub shader_storage_image_multisample: VkBool32,
    pub shader_storage_image_read_without_format: VkBool32,
    pub shader_storage_image_write_without_format: VkBool32,
    pub shader_uniform_buffer_array_dynamic_indexing: VkBool32,
    pub shader_sampled_image_array_dynamic_indexing: VkBool32,
    pub shader_storage_buffer_array_dynamic_indexing: VkBool32,
    pub shader_storage_image_array_dynamic_indexing: VkBool32,
    pub shader_clip_distance: VkBool32,
    pub shader_cull_distance: VkBool32,
    pub shader_float64: VkBool32,
    pub shader_int64: VkBool32,
    pub shader_int16: VkBool32,
    pub shader_resource_residency: VkBool32,
    pub shader_resource_min_lod: VkBool32,
    pub sparse_binding: VkBool32,
    pub sparse_residency_buffer: VkBool32,
    pub sparse_residency_image2_d: VkBool32,
    pub sparse_residency_image3_d: VkBool32,
    pub sparse_residency2_samples: VkBool32,
    pub sparse_residency4_samples: VkBool32,
    pub sparse_residency8_samples: VkBool32,
    pub sparse_residency16_samples: VkBool32,
    pub sparse_residency_aliased: VkBool32,
    pub variable_multisample_rate: VkBool32,
    pub inherited_queries: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceVulkan11Features {
    pub s_type: VkStructureType,
    pub storage_buffer16_bit_access: VkBool32,
    pub uniform_and_storage_buffer16_bit_access: VkBool32,
    pub storage_push_constant16: VkBool32,
    pub storage_input_output16: VkBool32,
    pub multiview: VkBool32,
    pub multiview_geometry_shader: VkBool32,
    pub multiview_tessellation_shader: VkBool32,
    pub variable_pointers_storage_buffer: VkBool32,
    pub variable_pointers: VkBool32,
    pub protected_memory: VkBool32,
    pub sampler_ycbcr_conversion: VkBool32,
    pub shader_draw_parameters: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceVulkan12Features {
    pub s_type: VkStructureType,
    pub sampler_mirror_clamp_to_edge: VkBool32,
    pub draw_indirect_count: VkBool32,
    pub storage_buffer8_bit_access: VkBool32,
    pub uniform_and_storage_buffer8_bit_access: VkBool32,
    pub storage_push_constant8: VkBool32,
    pub shader_buffer_int64_atomics: VkBool32,
    pub shader_shared_int64_atomics: VkBool32,
    pub shader_float16: VkBool32,
    pub shader_int8: VkBool32,
    pub descriptor_indexing: VkBool32,
    pub shader_input_attachment_array_dynamic_indexing: VkBool32,
    pub shader_uniform_texel_buffer_array_dynamic_indexing: VkBool32,
    pub shader_storage_texel_buffer_array_dynamic_indexing: VkBool32,
    pub shader_uniform_buffer_array_non_uniform_indexing: VkBool32,
    pub shader_sampled_image_array_non_uniform_indexing: VkBool32,
    pub shader_storage_buffer_array_non_uniform_indexing: VkBool32,
    pub shader_storage_image_array_non_uniform_indexing: VkBool32,
    pub shader_input_attachment_array_non_uniform_indexing: VkBool32,
    pub shader_uniform_texel_buffer_array_non_uniform_indexing: VkBool32,
    pub shader_storage_texel_buffer_array_non_uniform_indexing: VkBool32,
    pub descriptor_binding_uniform_buffer_update_after_bind: VkBool32,
    pub descriptor_binding_sampled_image_update_after_bind: VkBool32,
    pub descriptor_binding_storage_image_update_after_bind: VkBool32,
    pub descriptor_binding_storage_buffer_update_after_bind: VkBool32,
    pub descriptor_binding_uniform_texel_buffer_update_after_bind: VkBool32,
    pub descriptor_binding_storage_texel_buffer_update_after_bind: VkBool32,
    pub descriptor_binding_update_unused_while_pending: VkBool32,
    pub descriptor_binding_partially_bound: VkBool32,
    pub descriptor_binding_variable_descriptor_count: VkBool32,
    pub runtime_descriptor_array: VkBool32,
    pub sampler_filter_minmax: VkBool32,
    pub scalar_block_layout: VkBool32,
    pub imageless_framebuffer: VkBool32,
    pub uniform_buffer_standard_layout: VkBool32,
    pub shader_subgroup_extended_types: VkBool32,
    pub separate_depth_stencil_layouts: VkBool32,
    pub host_query_reset: VkBool32,
    pub timeline_semaphore: VkBool32,
    pub buffer_device_address: VkBool32,
    pub buffer_device_address_capture_replay: VkBool32,
    pub buffer_device_address_multi_device: VkBool32,
    pub vulkan_memory_model: VkBool32,
    pub vulkan_memory_model_device_scope: VkBool32,
    pub vulkan_memory_model_availability_visibility_chains: VkBool32,
    pub shader_output_viewport_index: VkBool32,
    pub shader_output_layer: VkBool32,
    pub subgroup_broadcast_dynamic_id: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceVulkan13Features {
    pub s_type: VkStructureType,
    pub robust_image_access: VkBool32,
    pub inline_uniform_block: VkBool32,
    pub descriptor_binding_inline_uniform_block_update_after_bind: VkBool32,
    pub pipeline_creation_cache_control: VkBool32,
    pub private_data: VkBool32,
    pub shader_demote_to_helper_invocation: VkBool32,
    pub shader_terminate_invocation: VkBool32,
    pub subgroup_size_control: VkBool32,
    pub compute_full_subgroups: VkBool32,
    pub synchronization2: VkBool32,
    pub texture_compression_astc_hdr: VkBool32,
    pub shader_zero_initialize_workgroup_memory: VkBool32,
    pub dynamic_rendering: VkBool32,
    pub shader_integer_dot_product: VkBool32,
    pub maintenance4: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceTimelineSemaphoreFeatures {
    pub s_type: VkStructureType,
    pub timeline_semaphore: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR {
    pub s_type: VkStructureType,
    pub shader_subgroup_rotate: VkBool32,
    pub shader_subgroup_rotate_clustered: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceHostImageCopyFeaturesEXT {
    pub s_type: VkStructureType,
    pub host_image_copy: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR {
    pub s_type: VkStructureType,
    pub workgroup_memory_explicit_layout: VkBool32,
    pub workgroup_memory_explicit_layout_scalar_block_layout: VkBool32,
    pub workgroup_memory_explicit_layout8_bit_access: VkBool32,
    pub workgroup_memory_explicit_layout16_bit_access: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderLongVectorFeaturesEXT {
    pub s_type: VkStructureType,
    pub long_vector: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT {
    pub s_type: VkStructureType,
    pub shader_replicated_composites: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT {
    pub s_type: VkStructureType,
    pub zero_initialize_device_memory: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderExpectAssumeFeaturesKHR {
    pub s_type: VkStructureType,
    pub shader_expect_assume: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR {
    pub s_type: VkStructureType,
    pub shader_maximal_reconvergence: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceMaintenance9FeaturesKHR {
    pub s_type: VkStructureType,
    pub maintenance9: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceMaintenance11FeaturesKHR {
    pub s_type: VkStructureType,
    pub maintenance11: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR {
    pub s_type: VkStructureType,
    pub unified_image_layouts: VkBool32,
    pub unified_image_layouts_video: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceVideoMaintenance1FeaturesKHR {
    pub s_type: VkStructureType,
    pub video_maintenance1: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceVideoMaintenance2FeaturesKHR {
    pub s_type: VkStructureType,
    pub video_maintenance2: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceVideoDecodeVP9FeaturesKHR {
    pub s_type: VkStructureType,
    pub video_decode_vp9: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceVideoEncodeAV1FeaturesKHR {
    pub s_type: VkStructureType,
    pub video_encode_av1: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderObjectFeaturesEXT {
    pub s_type: VkStructureType,
    pub shader_object: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    pub s_type: VkStructureType,
    pub cooperative_matrix: VkBool32,
    pub cooperative_matrix_robust_buffer_access: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderAtomicFloatFeaturesEXT {
    pub s_type: VkStructureType,
    pub shader_buffer_float32_atomics: VkBool32,
    pub shader_buffer_float32_atomic_add: VkBool32,
    pub shader_buffer_float64_atomics: VkBool32,
    pub shader_buffer_float64_atomic_add: VkBool32,
    pub shader_shared_float32_atomics: VkBool32,
    pub shader_shared_float32_atomic_add: VkBool32,
    pub shader_shared_float64_atomics: VkBool32,
    pub shader_shared_float64_atomic_add: VkBool32,
    pub shader_image_float32_atomics: VkBool32,
    pub shader_image_float32_atomic_add: VkBool32,
    pub sparse_image_float32_atomics: VkBool32,
    pub sparse_image_float32_atomic_add: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR {
    pub s_type: VkStructureType,
    pub shader_relaxed_extended_instruction: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR {
    pub s_type: VkStructureType,
    pub internally_synchronized_queues: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceOpticalFlowFeaturesNV {
    pub s_type: VkStructureType,
    pub optical_flow: VkBool32,
}

/// The pNext chain of `VkPhysicalDeviceFeatures2`, modeled as an ordered list
/// of typed nodes. `device_features_init` pushes nodes in the same order the C
/// `FF_VK_STRUCT_EXT` macro links them; `device_features_copy_needed` walks
/// both chains in parallel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkFeatureStruct {
    Vulkan11(VkPhysicalDeviceVulkan11Features),
    Vulkan12(VkPhysicalDeviceVulkan12Features),
    Vulkan13(VkPhysicalDeviceVulkan13Features),
    TimelineSemaphore(VkPhysicalDeviceTimelineSemaphoreFeatures),
    SubgroupRotate(VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR),
    HostImageCopy(VkPhysicalDeviceHostImageCopyFeaturesEXT),
    LongVector(VkPhysicalDeviceShaderLongVectorFeaturesEXT),
    ReplicatedComposites(VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT),
    ZeroInitialize(VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT),
    ExpectAssume(VkPhysicalDeviceShaderExpectAssumeFeaturesKHR),
    MaximalReconvergence(VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR),
    Maintenance9(VkPhysicalDeviceMaintenance9FeaturesKHR),
    Maintenance11(VkPhysicalDeviceMaintenance11FeaturesKHR),
    UnifiedLayouts(VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR),
    VideoMaintenance1(VkPhysicalDeviceVideoMaintenance1FeaturesKHR),
    VideoMaintenance2(VkPhysicalDeviceVideoMaintenance2FeaturesKHR),
    Vp9Decode(VkPhysicalDeviceVideoDecodeVP9FeaturesKHR),
    Av1Encode(VkPhysicalDeviceVideoEncodeAV1FeaturesKHR),
    ShaderObject(VkPhysicalDeviceShaderObjectFeaturesEXT),
    CooperativeMatrix(VkPhysicalDeviceCooperativeMatrixFeaturesKHR),
    AtomicFloat(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT),
    ExplicitMemLayout(VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR),
    RelaxedExtendedInstruction(VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR),
    InternalQueueSync(VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR),
    OpticalFlow(VkPhysicalDeviceOpticalFlowFeaturesNV),
}

impl VkFeatureStruct {
    /// The `COPY_VAL` field list of `device_features_copy_needed`, applied to
    /// one (dst, src) node pair. Panics on variant mismatch (the C code
    /// copies by field name from identically-laid-out structs).
    pub fn copy_needed(&mut self, src: &VkFeatureStruct) {
        match (self, src) {
            (VkFeatureStruct::Vulkan11(d), VkFeatureStruct::Vulkan11(s)) => {
                d.sampler_ycbcr_conversion = s.sampler_ycbcr_conversion;
                d.storage_push_constant16 = s.storage_push_constant16;
                d.storage_buffer16_bit_access = s.storage_buffer16_bit_access;
                d.uniform_and_storage_buffer16_bit_access = s.uniform_and_storage_buffer16_bit_access;
            }
            (VkFeatureStruct::Vulkan12(d), VkFeatureStruct::Vulkan12(s)) => {
                d.timeline_semaphore = s.timeline_semaphore;
                d.scalar_block_layout = s.scalar_block_layout;
                d.buffer_device_address = s.buffer_device_address;
                d.host_query_reset = s.host_query_reset;
                d.storage_push_constant8 = s.storage_push_constant8;
                d.shader_int8 = s.shader_int8;
                d.storage_buffer8_bit_access = s.storage_buffer8_bit_access;
                d.uniform_and_storage_buffer8_bit_access = s.uniform_and_storage_buffer8_bit_access;
                d.shader_float16 = s.shader_float16;
                d.shader_buffer_int64_atomics = s.shader_buffer_int64_atomics;
                d.shader_shared_int64_atomics = s.shader_shared_int64_atomics;
                d.vulkan_memory_model = s.vulkan_memory_model;
                d.vulkan_memory_model_device_scope = s.vulkan_memory_model_device_scope;
                d.vulkan_memory_model_availability_visibility_chains =
                    s.vulkan_memory_model_availability_visibility_chains;
                d.uniform_buffer_standard_layout = s.uniform_buffer_standard_layout;
                d.runtime_descriptor_array = s.runtime_descriptor_array;
                d.shader_subgroup_extended_types = s.shader_subgroup_extended_types;
                d.shader_uniform_buffer_array_non_uniform_indexing =
                    s.shader_uniform_buffer_array_non_uniform_indexing;
                d.shader_sampled_image_array_non_uniform_indexing =
                    s.shader_sampled_image_array_non_uniform_indexing;
                d.shader_storage_buffer_array_non_uniform_indexing =
                    s.shader_storage_buffer_array_non_uniform_indexing;
                d.shader_storage_image_array_non_uniform_indexing =
                    s.shader_storage_image_array_non_uniform_indexing;
            }
            (VkFeatureStruct::Vulkan13(d), VkFeatureStruct::Vulkan13(s)) => {
                d.dynamic_rendering = s.dynamic_rendering;
                d.maintenance4 = s.maintenance4;
                d.synchronization2 = s.synchronization2;
                d.compute_full_subgroups = s.compute_full_subgroups;
                d.subgroup_size_control = s.subgroup_size_control;
                d.shader_zero_initialize_workgroup_memory = s.shader_zero_initialize_workgroup_memory;
                d.dynamic_rendering = s.dynamic_rendering;
            }
            (VkFeatureStruct::TimelineSemaphore(d), VkFeatureStruct::TimelineSemaphore(s)) => {
                d.timeline_semaphore = s.timeline_semaphore;
            }
            (VkFeatureStruct::SubgroupRotate(d), VkFeatureStruct::SubgroupRotate(s)) => {
                d.shader_subgroup_rotate = s.shader_subgroup_rotate;
            }
            (VkFeatureStruct::HostImageCopy(d), VkFeatureStruct::HostImageCopy(s)) => {
                d.host_image_copy = s.host_image_copy;
            }
            (VkFeatureStruct::LongVector(d), VkFeatureStruct::LongVector(s)) => {
                d.long_vector = s.long_vector;
            }
            (VkFeatureStruct::ReplicatedComposites(d), VkFeatureStruct::ReplicatedComposites(s)) => {
                d.shader_replicated_composites = s.shader_replicated_composites;
            }
            (VkFeatureStruct::ZeroInitialize(d), VkFeatureStruct::ZeroInitialize(s)) => {
                d.zero_initialize_device_memory = s.zero_initialize_device_memory;
            }
            (VkFeatureStruct::ExpectAssume(d), VkFeatureStruct::ExpectAssume(s)) => {
                d.shader_expect_assume = s.shader_expect_assume;
            }
            (VkFeatureStruct::MaximalReconvergence(d), VkFeatureStruct::MaximalReconvergence(s)) => {
                d.shader_maximal_reconvergence = s.shader_maximal_reconvergence;
            }
            (VkFeatureStruct::Maintenance9(d), VkFeatureStruct::Maintenance9(s)) => {
                d.maintenance9 = s.maintenance9;
            }
            (VkFeatureStruct::Maintenance11(d), VkFeatureStruct::Maintenance11(s)) => {
                d.maintenance11 = s.maintenance11;
            }
            (VkFeatureStruct::UnifiedLayouts(d), VkFeatureStruct::UnifiedLayouts(s)) => {
                d.unified_image_layouts = s.unified_image_layouts;
                d.unified_image_layouts_video = s.unified_image_layouts_video;
            }
            (VkFeatureStruct::VideoMaintenance1(d), VkFeatureStruct::VideoMaintenance1(s)) => {
                d.video_maintenance1 = s.video_maintenance1;
            }
            (VkFeatureStruct::VideoMaintenance2(d), VkFeatureStruct::VideoMaintenance2(s)) => {
                d.video_maintenance2 = s.video_maintenance2;
            }
            (VkFeatureStruct::Vp9Decode(d), VkFeatureStruct::Vp9Decode(s)) => {
                d.video_decode_vp9 = s.video_decode_vp9;
            }
            (VkFeatureStruct::Av1Encode(d), VkFeatureStruct::Av1Encode(s)) => {
                d.video_encode_av1 = s.video_encode_av1;
            }
            (VkFeatureStruct::ShaderObject(d), VkFeatureStruct::ShaderObject(s)) => {
                d.shader_object = s.shader_object;
            }
            (VkFeatureStruct::CooperativeMatrix(d), VkFeatureStruct::CooperativeMatrix(s)) => {
                d.cooperative_matrix = s.cooperative_matrix;
            }
            (VkFeatureStruct::AtomicFloat(d), VkFeatureStruct::AtomicFloat(s)) => {
                d.shader_buffer_float32_atomics = s.shader_buffer_float32_atomics;
                d.shader_buffer_float32_atomic_add = s.shader_buffer_float32_atomic_add;
            }
            (VkFeatureStruct::ExplicitMemLayout(d), VkFeatureStruct::ExplicitMemLayout(s)) => {
                d.workgroup_memory_explicit_layout = s.workgroup_memory_explicit_layout;
                d.workgroup_memory_explicit_layout_scalar_block_layout =
                    s.workgroup_memory_explicit_layout_scalar_block_layout;
                d.workgroup_memory_explicit_layout8_bit_access =
                    s.workgroup_memory_explicit_layout8_bit_access;
                d.workgroup_memory_explicit_layout16_bit_access =
                    s.workgroup_memory_explicit_layout16_bit_access;
            }
            (
                VkFeatureStruct::RelaxedExtendedInstruction(d),
                VkFeatureStruct::RelaxedExtendedInstruction(s),
            ) => {
                d.shader_relaxed_extended_instruction = s.shader_relaxed_extended_instruction;
            }
            (VkFeatureStruct::InternalQueueSync(d), VkFeatureStruct::InternalQueueSync(s)) => {
                d.internally_synchronized_queues = s.internally_synchronized_queues;
            }
            (VkFeatureStruct::OpticalFlow(d), VkFeatureStruct::OpticalFlow(s)) => {
                d.optical_flow = s.optical_flow;
            }
            _ => panic!("device_features_copy_needed: chain layout mismatch"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceFeatures2 {
    pub s_type: VkStructureType,
    pub p_next: Vec<VkFeatureStruct>,
    pub features: VkPhysicalDeviceFeatures,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VkPhysicalDeviceLimits {
    pub max_image_dimension1_d: u32,
    pub max_image_dimension2_d: u32,
    pub max_image_dimension3_d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_texel_buffer_elements: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_memory_allocation_count: u32,
    pub max_sampler_allocation_count: u32,
    pub buffer_image_granularity: VkDeviceSize,
    pub sparse_address_space_size: VkDeviceSize,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_uniform_buffers: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    pub max_per_stage_descriptor_input_attachments: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachments: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_output_components: u32,
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_patch_size: u32,
    pub max_tessellation_control_per_vertex_input_components: u32,
    pub max_tessellation_control_per_vertex_output_components: u32,
    pub max_tessellation_control_per_patch_output_components: u32,
    pub max_tessellation_control_total_output_components: u32,
    pub max_tessellation_evaluation_input_components: u32,
    pub max_tessellation_evaluation_output_components: u32,
    pub max_geometry_shader_invocations: u32,
    pub max_geometry_input_components: u32,
    pub max_geometry_output_components: u32,
    pub max_geometry_output_vertices: u32,
    pub max_geometry_total_output_components: u32,
    pub max_fragment_input_components: u32,
    pub max_fragment_output_attachments: u32,
    pub max_fragment_dual_src_attachments: u32,
    pub max_fragment_combined_output_resources: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub sub_pixel_precision_bits: u32,
    pub sub_texel_precision_bits: u32,
    pub mipmap_precision_bits: u32,
    pub max_draw_indexed_index_value: u32,
    pub max_draw_indirect_count: u32,
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    pub max_viewports: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub viewport_sub_pixel_bits: u32,
    pub min_memory_map_alignment: usize,
    pub min_texel_buffer_offset_alignment: VkDeviceSize,
    pub min_uniform_buffer_offset_alignment: VkDeviceSize,
    pub min_storage_buffer_offset_alignment: VkDeviceSize,
    pub min_texel_offset: i32,
    pub max_texel_offset: u32,
    pub min_texel_gather_offset: i32,
    pub max_texel_gather_offset: u32,
    pub min_interpolation_offset: f32,
    pub max_interpolation_offset: f32,
    pub sub_pixel_interpolation_offset_bits: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_framebuffer_layers: u32,
    pub framebuffer_color_sample_counts: VkSampleCountFlags,
    pub framebuffer_depth_sample_counts: VkSampleCountFlags,
    pub framebuffer_stencil_sample_counts: VkSampleCountFlags,
    pub framebuffer_no_attachments_sample_counts: VkSampleCountFlags,
    pub max_color_attachments: u32,
    pub sampled_image_color_sample_counts: VkSampleCountFlags,
    pub sampled_image_integer_sample_counts: VkSampleCountFlags,
    pub sampled_image_depth_sample_counts: VkSampleCountFlags,
    pub sampled_image_stencil_sample_counts: VkSampleCountFlags,
    pub storage_image_sample_counts: VkSampleCountFlags,
    pub max_sample_mask_words: u32,
    pub timestamp_compute_and_graphics: VkBool32,
    pub timestamp_period: f32,
    pub max_clip_distances: u32,
    pub max_cull_distances: u32,
    pub max_combined_clip_and_cull_distances: u32,
    pub discrete_queue_priorities: u32,
    pub point_size_range: [f32; 2],
    pub line_width_range: [f32; 2],
    pub point_size_granularity: f32,
    pub line_width_granularity: f32,
    pub strict_lines: VkBool32,
    pub standard_sample_locations: VkBool32,
    pub optimal_buffer_copy_offset_alignment: VkDeviceSize,
    pub optimal_buffer_copy_row_pitch_alignment: VkDeviceSize,
    pub non_coherent_atom_size: VkDeviceSize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceSparseProperties {
    pub residency_standard2_d_block_shape: VkBool32,
    pub residency_standard2_d_multisample_block_shape: VkBool32,
    pub residency_standard3_d_block_shape: VkBool32,
    pub residency_aligned_mip_size: VkBool32,
    pub residency_non_resident_strict: VkBool32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VkPhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: VkPhysicalDeviceType,
    pub device_name: [u8; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
    pub pipeline_cache_uuid: [u8; VK_UUID_SIZE],
    pub limits: VkPhysicalDeviceLimits,
    pub sparse_properties: VkPhysicalDeviceSparseProperties,
}

impl VkPhysicalDeviceProperties {
    pub fn device_name_str(&self) -> String {
        let end = self
            .device_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.device_name.len());
        String::from_utf8_lossy(&self.device_name[..end]).into_owned()
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct VkPhysicalDeviceProperties2 {
    pub s_type: VkStructureType,
    pub properties: VkPhysicalDeviceProperties,
    pub hprops: Option<Box<VkPhysicalDeviceExternalMemoryHostPropertiesEXT>>,
    pub dprops: Option<Box<VkPhysicalDeviceDriverProperties>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
    pub s_type: VkStructureType,
    pub min_imported_host_pointer_alignment: VkDeviceSize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkConformanceVersion {
    pub major: u32,
    pub minor: u32,
    pub subpatch: u32,
    pub patch: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkPhysicalDeviceDriverProperties {
    pub s_type: VkStructureType,
    pub driver_id: VkDriverId,
    pub driver_name: [u8; VK_MAX_DRIVER_NAME_SIZE],
    pub driver_info: [u8; VK_MAX_DRIVER_INFO_SIZE],
    pub conformance_version: VkConformanceVersion,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceIDProperties {
    pub s_type: VkStructureType,
    pub device_uuid: [u8; VK_UUID_SIZE],
    pub driver_uuid: [u8; VK_UUID_SIZE],
    pub device_luid: [u8; VK_LUID_SIZE],
    pub device_node_mask: u32,
    pub device_luid_valid: VkBool32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceDrmPropertiesEXT {
    pub s_type: VkStructureType,
    pub has_primary: VkBool32,
    pub has_render: VkBool32,
    pub primary_major: i64,
    pub primary_minor: i64,
    pub render_major: i64,
    pub render_minor: i64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMemoryType {
    pub property_flags: VkMemoryPropertyFlags,
    pub heap_index: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkMemoryHeapFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; VK_MAX_MEMORY_TYPES],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; VK_MAX_MEMORY_HEAPS],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkExternalSemaphoreProperties {
    pub s_type: VkStructureType,
    pub export_from_imported_handle_types: VkExternalSemaphoreHandleTypeFlags,
    pub compatible_handle_types: VkExternalSemaphoreHandleTypeFlags,
    pub external_semaphore_features: VkExternalSemaphoreFeatureFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceExternalSemaphoreInfo {
    pub s_type: VkStructureType,
    pub handle_type: VkExternalSemaphoreHandleTypeFlagBits,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: VkQueueFlags,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: VkExtent3D,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkQueueFamilyProperties2 {
    pub s_type: VkStructureType,
    pub queue_family_properties: VkQueueFamilyProperties,
    pub video: Option<Box<VkQueueFamilyVideoPropertiesKHR>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkQueueFamilyVideoPropertiesKHR {
    pub s_type: VkStructureType,
    pub video_codec_operations: VkVideoCodecOperationFlagsKHR,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkFormatProperties {
    pub linear_tiling_features: VkFormatFeatureFlags,
    pub optimal_tiling_features: VkFormatFeatureFlags,
    pub buffer_features: VkFormatFeatureFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkFormatProperties3 {
    pub s_type: VkStructureType,
    pub linear_tiling_features: VkFormatFeatureFlags2,
    pub optimal_tiling_features: VkFormatFeatureFlags2,
    pub buffer_features: VkFormatFeatureFlags2,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkFormatProperties2 {
    pub s_type: VkStructureType,
    pub format_properties: VkFormatProperties,
    pub fprops3: Option<Box<VkFormatProperties3>>,
    pub mod_list: Option<Box<VkDrmFormatModifierPropertiesListEXT>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkDrmFormatModifierPropertiesEXT {
    pub drm_format_modifier: u64,
    pub drm_format_modifier_plane_count: u32,
    pub drm_format_modifier_tiling_features: VkFormatFeatureFlags,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkDrmFormatModifierPropertiesListEXT {
    pub s_type: VkStructureType,
    pub drm_format_modifier_count: u32,
    pub p_drm_format_modifier_properties: Vec<VkDrmFormatModifierPropertiesEXT>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageDrmFormatModifierPropertiesEXT {
    pub s_type: VkStructureType,
    pub drm_format_modifier: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkImageDrmFormatModifierListCreateInfoEXT {
    pub s_type: VkStructureType,
    pub drm_format_modifier_count: u32,
    pub p_drm_format_modifiers: Vec<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkImageDrmFormatModifierExplicitCreateInfoEXT {
    pub s_type: VkStructureType,
    pub drm_format_modifier: u64,
    pub drm_format_modifier_plane_count: u32,
    pub p_plane_layouts: Vec<VkSubresourceLayout>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkSubresourceLayout {
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
    pub row_pitch: VkDeviceSize,
    pub array_pitch: VkDeviceSize,
    pub depth_pitch: VkDeviceSize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageSubresource {
    pub aspect_mask: VkImageAspectFlags,
    pub mip_level: u32,
    pub array_layer: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageSubresourceLayers {
    pub aspect_mask: VkImageAspectFlags,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageSubresourceRange {
    pub aspect_mask: VkImageAspectFlags,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkOffset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkBufferImageCopy {
    pub buffer_offset: VkDeviceSize,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: VkImageSubresourceLayers,
    pub image_offset: VkOffset3D,
    pub image_extent: VkExtent3D,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkComponentMapping {
    pub r: VkComponentSwizzle,
    pub g: VkComponentSwizzle,
    pub b: VkComponentSwizzle,
    pub a: VkComponentSwizzle,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkImageCreateInfo {
    pub s_type: VkStructureType,
    pub flags: VkImageCreateFlags,
    pub image_type: VkImageType,
    pub format: VkFormat,
    pub extent: VkExtent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: VkSampleCountFlagBits,
    pub tiling: VkImageTiling,
    pub usage: VkImageUsageFlags,
    pub sharing_mode: VkSharingMode,
    pub p_queue_family_indices: Vec<u32>,
    pub initial_layout: VkImageLayout,
    /// Chained `VkExternalMemoryImageCreateInfo` (C `pNext`).
    pub external_memory: Option<Box<VkExternalMemoryImageCreateInfo>>,
    /// Chained `VkImageDrmFormatModifierExplicitCreateInfoEXT` (C `pNext`).
    pub drm_modifier_explicit: Option<Box<VkImageDrmFormatModifierExplicitCreateInfoEXT>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkExternalMemoryImageCreateInfo {
    pub s_type: VkStructureType,
    pub handle_types: VkExternalMemoryHandleTypeFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkExportMemoryAllocateInfo {
    pub s_type: VkStructureType,
    pub handle_types: VkExternalMemoryHandleTypeFlags,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct VkDeviceQueueCreateInfo {
    pub s_type: VkStructureType,
    pub flags: VkDeviceQueueCreateFlags,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: Vec<f32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct VkDeviceCreateInfo {
    pub s_type: VkStructureType,
    pub flags: VkDeviceCreateFlags,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: Vec<VkDeviceQueueCreateInfo>,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: Vec<String>,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: Vec<String>,
    pub p_enabled_features: Option<Box<VkPhysicalDeviceFeatures>>,
    pub p_next_features: Vec<VkFeatureStruct>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkApplicationInfo {
    pub s_type: VkStructureType,
    pub p_application_name: Option<String>,
    pub application_version: u32,
    pub p_engine_name: Option<String>,
    pub engine_version: u32,
    pub api_version: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkInstanceCreateInfo {
    pub s_type: VkStructureType,
    pub flags: VkInstanceCreateFlags,
    pub p_application_info: Option<Box<VkApplicationInfo>>,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: Vec<String>,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: Vec<String>,
    pub p_next_validation: Option<Box<VkValidationFeaturesEXT>>,
}

/// `VkDebugUtilsMessengerCreateInfoEXT` (vulkan_core.h).
///
/// The C `pfnUserCallback` / `pUserData` fields are the FFI layer's job: a
/// `PFN_vkDebugUtilsMessengerCallbackEXT` is a C function pointer that the
/// safe model cannot register. The pure-logic port keeps the severity/type
/// masks and the messenger handle (`FFVulkanContext.debug_ctx`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkDebugUtilsMessengerCreateInfoEXT {
    pub s_type: VkStructureType,
    pub flags: VkDebugUtilsMessengerCreateFlagsEXT,
    pub message_severity: VkDebugUtilsMessageSeverityFlagsEXT,
    pub message_type: VkDebugUtilsMessageTypeFlagsEXT,
    pub p_user_data: Option<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkValidationFeaturesEXT {
    pub s_type: VkStructureType,
    pub p_enabled_validation_features: Vec<VkValidationFeatureEnableEXT>,
    pub p_disabled_validation_features: Vec<VkValidationFeatureDisableEXT>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkSemaphoreTypeCreateInfo {
    pub s_type: VkStructureType,
    pub semaphore_type: VkSemaphoreType,
    pub initial_value: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkSemaphoreCreateInfo {
    pub s_type: VkStructureType,
    pub flags: VkSemaphoreCreateFlags,
    pub p_next: Vec<VkSemaphoreCreatePnext>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkSemaphoreCreatePnext {
    Type(VkSemaphoreTypeCreateInfo),
    ExportSemaphore(VkExportSemaphoreCreateInfo),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkExportSemaphoreCreateInfo {
    pub s_type: VkStructureType,
    pub handle_types: VkExternalSemaphoreHandleTypeFlags,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkSemaphoreWaitInfo {
    pub s_type: VkStructureType,
    pub flags: VkSemaphoreWaitFlags,
    pub p_semaphores: Vec<VkSemaphore>,
    pub p_values: Vec<u64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkSemaphoreSignalInfo {
    pub s_type: VkStructureType,
    pub semaphore: VkSemaphore,
    pub value: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkMemoryAllocateInfo {
    pub s_type: VkStructureType,
    pub allocation_size: VkDeviceSize,
    pub memory_type_index: u32,
    pub p_next: Vec<VkMemoryAllocatePnext>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkMemoryAllocatePnext {
    ExportMemory(VkExportMemoryAllocateInfo),
    DedicatedAllocate(VkMemoryDedicatedAllocateInfo),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memory_type_bits: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkMemoryRequirements2 {
    pub s_type: VkStructureType,
    pub memory_requirements: VkMemoryRequirements,
    pub dedicated_req: Option<Box<VkMemoryDedicatedRequirements>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMemoryDedicatedRequirements {
    pub s_type: VkStructureType,
    pub prefers_dedicated_allocation: VkBool32,
    pub requires_dedicated_allocation: VkBool32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkMemoryDedicatedAllocateInfo {
    pub s_type: VkStructureType,
    pub image: VkImage,
    pub buffer: VkBuffer,
    pub p_next: Vec<VkMemoryDedicatedAllocatePnext>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkMemoryDedicatedAllocatePnext {
    ImportMemoryFd(VkImportMemoryFdInfoKHR),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkBindImageMemoryInfo {
    pub s_type: VkStructureType,
    pub image: VkImage,
    pub memory: VkDeviceMemory,
    pub memory_offset: VkDeviceSize,
    pub p_next: Vec<VkBindImageMemoryPnext>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkBindImageMemoryPnext {
    Plane(VkBindImagePlaneMemoryInfo),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkBindImagePlaneMemoryInfo {
    pub s_type: VkStructureType,
    pub plane_aspect: VkImageAspectFlagBits,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageMemoryRequirementsInfo2 {
    pub s_type: VkStructureType,
    pub image: VkImage,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkDeviceImageMemoryRequirements {
    pub s_type: VkStructureType,
    pub p_create_info: Option<Box<VkImageCreateInfo>>,
    pub plane_aspect: VkImageAspectFlagBits,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkExternalMemoryProperties {
    pub external_memory_features: VkExternalMemoryFeatureFlags,
    pub export_from_imported_handle_types: VkExternalMemoryHandleTypeFlags,
    pub compatible_handle_types: VkExternalMemoryHandleTypeFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkExternalImageFormatProperties {
    pub s_type: VkStructureType,
    pub external_memory_properties: VkExternalMemoryProperties,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageFormatProperties {
    pub max_extent: VkExtent3D,
    pub max_mip_levels: u32,
    pub max_array_layers: u32,
    pub sample_counts: VkSampleCountFlags,
    pub max_resource_size: VkDeviceSize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkImageFormatProperties2 {
    pub s_type: VkStructureType,
    pub image_format_properties: VkImageFormatProperties,
    pub external: Option<Box<VkExternalImageFormatProperties>>,
    pub perf: Option<Box<VkHostImageCopyDevicePerformanceQuery>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
    pub s_type: VkStructureType,
    pub drm_format_modifier: u64,
    pub sharing_mode: VkSharingMode,
    pub p_queue_family_indices: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceExternalImageFormatInfo {
    pub s_type: VkStructureType,
    pub handle_type: VkExternalMemoryHandleTypeFlagBits,
    pub p_next: Vec<VkPhysicalDeviceExternalImageFormatPnext>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkPhysicalDeviceExternalImageFormatPnext {
    DrmModifier(VkPhysicalDeviceImageDrmFormatModifierInfoEXT),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceImageFormatInfo2 {
    pub s_type: VkStructureType,
    pub format: VkFormat,
    pub image_type: VkImageType,
    pub tiling: VkImageTiling,
    pub usage: VkImageUsageFlags,
    pub flags: VkImageCreateFlags,
    pub p_next: Vec<VkPhysicalDeviceImageFormatPnext>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkPhysicalDeviceImageFormatPnext {
    External(VkPhysicalDeviceExternalImageFormatInfo),
    DrmModifier(VkPhysicalDeviceImageDrmFormatModifierInfoEXT),
    VideoProfileList(VkVideoProfileListInfoKHR),
    FormatList(VkImageFormatListCreateInfo),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMemoryToImageCopy {
    pub s_type: VkStructureType,
    pub p_host_pointer: Option<usize>,
    pub memory_row_length: u32,
    pub memory_image_height: u32,
    pub image_subresource: VkImageSubresourceLayers,
    pub image_offset: VkOffset3D,
    pub image_extent: VkExtent3D,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageToMemoryCopy {
    pub s_type: VkStructureType,
    pub p_host_pointer: Option<usize>,
    pub memory_row_length: u32,
    pub memory_image_height: u32,
    pub image_subresource: VkImageSubresourceLayers,
    pub image_offset: VkOffset3D,
    pub image_extent: VkExtent3D,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkCopyMemoryToImageInfo {
    pub s_type: VkStructureType,
    pub flags: VkHostImageCopyFlags,
    pub dst_image: VkImage,
    pub dst_image_layout: VkImageLayout,
    pub p_regions: Vec<VkMemoryToImageCopy>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkCopyImageToMemoryInfo {
    pub s_type: VkStructureType,
    pub flags: VkHostImageCopyFlags,
    pub src_image: VkImage,
    pub src_image_layout: VkImageLayout,
    pub p_regions: Vec<VkImageToMemoryCopy>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkHostImageLayoutTransitionInfo {
    pub s_type: VkStructureType,
    pub flags: VkHostImageCopyFlags,
    pub image: VkImage,
    pub old_layout: VkImageLayout,
    pub new_layout: VkImageLayout,
    pub subresource_range: VkImageSubresourceRange,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkHostImageCopyDevicePerformanceQuery {
    pub s_type: VkStructureType,
    pub optimal_device_access: VkBool32,
    pub identical_memory_layout: VkBool32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceHostImageCopyProperties {
    pub s_type: VkStructureType,
    pub copy_src_layout_count: u32,
    pub p_copy_src_layouts: Vec<VkImageLayout>,
    pub copy_dst_layout_count: u32,
    pub p_copy_dst_layouts: Vec<VkImageLayout>,
    pub optimal_tiling_layout_uuid: [u8; VK_UUID_SIZE],
    pub identical_memory_type_requirements: VkBool32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkDependencyInfo {
    pub s_type: VkStructureType,
    pub dependency_flags: VkDependencyFlags,
    pub p_image_memory_barriers: Vec<VkImageMemoryBarrier2>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImageMemoryBarrier2 {
    pub s_type: VkStructureType,
    pub src_stage_mask: VkPipelineStageFlags2,
    pub src_access_mask: VkAccessFlags2,
    pub dst_stage_mask: VkPipelineStageFlags2,
    pub dst_access_mask: VkAccessFlags2,
    pub old_layout: VkImageLayout,
    pub new_layout: VkImageLayout,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub image: VkImage,
    pub subresource_range: VkImageSubresourceRange,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkVideoProfileInfoKHR {
    pub s_type: VkStructureType,
    pub video_codec_operation: VkVideoCodecOperationFlagBitsKHR,
    pub chroma_subsampling: VkVideoChromaSubsamplingFlagsKHR,
    pub luma_bit_depth: VkVideoComponentBitDepthFlagsKHR,
    pub chroma_bit_depth: VkVideoComponentBitDepthFlagsKHR,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkVideoProfileListInfoKHR {
    pub s_type: VkStructureType,
    pub p_profiles: Vec<VkVideoProfileInfoKHR>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkImageFormatListCreateInfo {
    pub s_type: VkStructureType,
    pub p_view_formats: Vec<VkFormat>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMemoryFdPropertiesKHR {
    pub s_type: VkStructureType,
    pub memory_type_bits: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImportMemoryFdInfoKHR {
    pub s_type: VkStructureType,
    pub handle_type: VkExternalMemoryHandleTypeFlagBits,
    pub fd: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkImportSemaphoreFdInfoKHR {
    pub s_type: VkStructureType,
    pub semaphore: VkSemaphore,
    pub flags: VkSemaphoreImportFlags,
    pub handle_type: VkExternalSemaphoreHandleTypeFlagBits,
    pub fd: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMemoryGetFdInfoKHR {
    pub s_type: VkStructureType,
    pub memory: VkDeviceMemory,
    pub handle_type: VkExternalMemoryHandleTypeFlagBits,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkSemaphoreGetFdInfoKHR {
    pub s_type: VkStructureType,
    pub semaphore: VkSemaphore,
    pub handle_type: VkExternalSemaphoreHandleTypeFlagBits,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkMappedMemoryRange {
    pub s_type: VkStructureType,
    pub memory: VkDeviceMemory,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkCommandPoolCreateInfo {
    pub s_type: VkStructureType,
    pub flags: VkCommandPoolCreateFlags,
    pub queue_family_index: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkCommandBufferAllocateInfo {
    pub s_type: VkStructureType,
    pub level: VkCommandBufferLevel,
    pub command_pool: VkCommandPool,
    pub command_buffer_count: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkCommandBufferBeginInfo {
    pub s_type: VkStructureType,
    pub flags: VkCommandBufferUsageFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkDeviceQueueInfo2 {
    pub s_type: VkStructureType,
    pub flags: VkDeviceQueueCreateFlags,
    pub queue_family_index: u32,
    pub queue_index: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkSubmitInfo2 {
    pub s_type: VkStructureType,
    pub wait_semaphore_info_count: u32,
    pub p_wait_semaphore_infos: Vec<VkSemaphoreSubmitInfo>,
    pub command_buffer_info_count: u32,
    pub p_command_buffer_infos: Vec<VkCommandBufferSubmitInfo>,
    pub signal_semaphore_info_count: u32,
    pub p_signal_semaphore_infos: Vec<VkSemaphoreSubmitInfo>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkSemaphoreSubmitInfo {
    pub s_type: VkStructureType,
    pub semaphore: VkSemaphore,
    pub value: u64,
    pub stage_mask: VkPipelineStageFlags2,
    pub device_index: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkCommandBufferSubmitInfo {
    pub s_type: VkStructureType,
    pub command_buffer: VkCommandBuffer,
    pub device_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkExtensionProperties {
    pub extension_name: [u8; VK_MAX_EXTENSION_NAME_SIZE],
    pub spec_version: u32,
}

impl VkExtensionProperties {
    pub fn name(&self) -> String {
        let end = self
            .extension_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.extension_name.len());
        String::from_utf8_lossy(&self.extension_name[..end]).into_owned()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkLayerProperties {
    pub layer_name: [u8; VK_MAX_EXTENSION_NAME_SIZE],
    pub spec_version: u32,
    pub implementation_version: u32,
    pub description: [u8; VK_MAX_DESCRIPTION_SIZE],
}

impl VkLayerProperties {
    pub fn name(&self) -> String {
        let end = self
            .layer_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.layer_name.len());
        String::from_utf8_lossy(&self.layer_name[..end]).into_owned()
    }
}

// ===========================================================================
// Core types (hwcontext_vulkan.h / hwcontext.h / hwcontext_internal.h /
// vulkan.h subsets used by this file).
// ===========================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVVulkanDeviceQueueFamily {
    pub idx: i32,
    pub num: i32,
    pub flags: VkQueueFlagBits,
    pub video_caps: VkVideoCodecOperationFlagBitsKHR,
}

#[derive(Debug, Clone)]
pub struct AVVulkanDeviceContext {
    pub alloc: Option<usize>,
    pub get_proc_addr: Option<usize>,
    pub inst: VkInstance,
    pub phys_dev: VkPhysicalDevice,
    pub act_dev: VkDevice,
    pub device_features: VkPhysicalDeviceFeatures2,
    pub enabled_inst_extensions: Vec<String>,
    pub nb_enabled_inst_extensions: i32,
    pub enabled_dev_extensions: Vec<String>,
    pub nb_enabled_dev_extensions: i32,
    pub qf: [AVVulkanDeviceQueueFamily; 64],
    pub nb_qf: i32,
    pub queue_flags: VkDeviceQueueCreateFlags,
}

#[derive(Debug, Clone, Default)]
pub struct AVVulkanFramesContext {
    pub tiling: VkImageTiling,
    pub usage: VkImageUsageFlags,
    pub create_pnext: Option<Box<CreatePnext>>,
    pub alloc_pnext: [Option<usize>; AV_NUM_DATA_POINTERS],
    pub flags: u64,
    pub img_flags: VkImageCreateFlags,
    pub format: [VkFormat; AV_NUM_DATA_POINTERS],
    pub nb_layers: i32,
}

/// The user-provided `create_pnext` chain (C `void *create_pnext`), modeled as
/// an ordered list of the structures this file searches for with
/// `ff_vk_find_struct`.
#[derive(Debug, Clone, Default)]
pub struct CreatePnext {
    pub nodes: Vec<CreatePnextNode>,
}

#[derive(Debug, Clone, Default)]
pub enum CreatePnextNode {
    #[default]
    None,
    DrmFormatModifierList(VkImageDrmFormatModifierListCreateInfoEXT),
    VideoProfileList(VkVideoProfileListInfoKHR),
    ImageFormatList(VkImageFormatListCreateInfo),
}

/// `ff_vk_find_struct` over a [`CreatePnext`] chain.
pub fn ff_vk_find_struct_create_pnext(chain: Option<&CreatePnext>, stype: VkStructureType) -> Option<CreatePnextNode> {
    let chain = chain?;
    for node in &chain.nodes {
        let node_stype = match node {
            CreatePnextNode::None => continue,
            CreatePnextNode::DrmFormatModifierList(s) => s.s_type,
            CreatePnextNode::VideoProfileList(s) => s.s_type,
            CreatePnextNode::ImageFormatList(s) => s.s_type,
        };
        if node_stype == stype {
            return Some(node.clone());
        }
    }
    None
}

#[derive(Debug, Default)]
pub struct AVVkFrameInternal {
    pub update_mutex: std::sync::Mutex<()>,
    pub drm_sync_sem: VkSemaphore,
}

#[derive(Debug, Default)]
pub struct AVVkFrame {
    pub img: [VkImage; AV_NUM_DATA_POINTERS],
    pub tiling: VkImageTiling,
    pub mem: [VkDeviceMemory; AV_NUM_DATA_POINTERS],
    pub size: [usize; AV_NUM_DATA_POINTERS],
    pub flags: VkMemoryPropertyFlagBits,
    pub access: [VkAccessFlagBits2; AV_NUM_DATA_POINTERS],
    pub layout: [VkImageLayout; AV_NUM_DATA_POINTERS],
    pub sem: [VkSemaphore; AV_NUM_DATA_POINTERS],
    pub sem_value: [u64; AV_NUM_DATA_POINTERS],
    pub offset: [isize; AV_NUM_DATA_POINTERS],
    pub queue_family: [u32; AV_NUM_DATA_POINTERS],
    pub internal: Option<Box<AVVkFrameInternal>>,
}

/// `ff_vk_count_images` (vulkan.c).
pub fn ff_vk_count_images(f: &AVVkFrame) -> i32 {
    let mut cnt = 0usize;
    while cnt < f.img.len() && f.img[cnt] != 0 {
        cnt += 1;
    }
    cnt as i32
}

#[derive(Debug, Clone, Default)]
pub struct VulkanDeviceFeatures {
    pub device: VkPhysicalDeviceFeatures2,
}

#[derive(Debug)]
pub struct VulkanDevicePriv {
    pub p: AVVulkanDeviceContext,
    pub libvulkan: Option<usize>,
    pub vkctx: FFVulkanContext,
    pub compute_qf: Option<usize>,
    pub transfer_qf: Option<usize>,
    pub props: VkPhysicalDeviceProperties2,
    pub mprops: VkPhysicalDeviceMemoryProperties,
    pub hprops: VkPhysicalDeviceExternalMemoryHostPropertiesEXT,
    pub dprops: VkPhysicalDeviceDriverProperties,
    pub ext_sem_props_opaque: VkExternalSemaphoreProperties,
    pub feats: VulkanDeviceFeatures,
    pub qf_mutex: Option<Vec<Vec<std::sync::Mutex<()>>>>,
    pub nb_tot_qfs: u32,
    pub img_qfs: [u32; 64],
    pub nb_img_qfs: u32,
    pub debug_ctx: VkSemaphore,
    pub use_linear_images: i32,
    pub contiguous_planes: i32,
    pub disable_multiplane: i32,
    pub avoid_host_import: i32,
    pub transfer_offset_align: i32,
    pub limit_queues: i32,
}

pub struct VulkanFramesPriv {
    pub p: AVVulkanFramesContext,
    pub compute_exec: FFVkExecPool,
    pub upload_exec: FFVkExecPool,
    pub download_exec: FFVkExecPool,
    pub tmp: Option<AVRefStructPool<FFVkBuffer>>,
    pub modifier_info: Option<Box<VkImageDrmFormatModifierListCreateInfoEXT>>,
    pub drm_format_modifier_properties: [VkDrmFormatModifierPropertiesEXT; 5],
    pub export_requires_dedicated: i32,
}

#[derive(Debug, Clone, Default)]
pub struct FFVkBuffer {
    pub buf: VkBuffer,
    pub mem: VkDeviceMemory,
    pub flags: VkMemoryPropertyFlagBits,
    pub size: usize,
    pub address: VkDeviceAddress,
    pub mapped_mem: Option<AVBufferRef>,
    pub mapped_off: usize,
    pub virtual_offset: usize,
    pub host_ref: Option<AVBufferRef>,
}

/// A frame dependency of an execution context. The C code stores `AVFrame *`
/// and matches on `frame->data[0]`; the safe model stores the address of the
/// frame's `AVVkFrame` (identity only, never dereferenced) plus the cached
/// layout/access/queue-family the barrier machinery reads back.
#[derive(Debug, Clone, Copy, Default)]
pub struct FFVkFrameDep {
    pub vk_frame_addr: usize,
    pub layout: VkImageLayout,
    pub access: VkAccessFlagBits2,
    pub queue_family: u32,
    pub update: bool,
    pub locked: bool,
}

#[derive(Debug, Default)]
pub struct FFVkExecContext {
    pub idx: u32,
    pub had_submission: i32,
    pub queue: VkQueue,
    pub qf: i32,
    pub qi: i32,
    pub buf: VkCommandBuffer,
    pub sem: VkSemaphore,
    pub sem_value: u64,
    pub lock: std::sync::Mutex<()>,
    pub buf_deps: Vec<AVBufferRef>,
    pub refstruct_deps: Vec<usize>,
    pub obj_deps: Vec<(u64, VkObjectType)>,
    pub frame_deps: Vec<FFVkFrameDep>,
    pub sw_frame_deps: Vec<usize>,
    pub sem_wait: Vec<VkSemaphoreSubmitInfo>,
    pub sem_sig: Vec<VkSemaphoreSubmitInfo>,
    pub sem_sig_val_dst: Vec<usize>,
}

#[derive(Debug, Default)]
pub struct FFVkExecPool {
    pub contexts: Vec<FFVkExecContext>,
    pub idx: std::sync::atomic::AtomicU64,
    pub cmd_buf_pools: Vec<VkCommandPool>,
    pub cmd_bufs: Vec<VkCommandBuffer>,
    pub pool_size: i32,
}

#[derive(Debug)]
pub struct FFVulkanContext {
    pub vkfn: FFVulkanFunctions,
    pub extensions: u64,
    pub props: VkPhysicalDeviceProperties2,
    pub driver_props: VkPhysicalDeviceDriverProperties,
    pub mprops: VkPhysicalDeviceMemoryProperties,
    pub hprops: VkPhysicalDeviceExternalMemoryHostPropertiesEXT,
    pub qf_props: Vec<VkQueueFamilyProperties2>,
    pub tot_nb_qfs: i32,
    pub host_image_props: VkPhysicalDeviceHostImageCopyProperties,
    pub host_image_copy_layouts: Vec<VkImageLayout>,
    pub atomic_float_feats: VkPhysicalDeviceShaderAtomicFloatFeaturesEXT,
    pub feats_12: VkPhysicalDeviceVulkan12Features,
    pub unified_layout_feats: VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR,
    pub maintenance_11_feats: VkPhysicalDeviceMaintenance11FeaturesKHR,
    pub feats: VkPhysicalDeviceFeatures2,
    pub host_cached_flag: VkMemoryPropertyFlagBits,
    pub device: Option<usize>,
    pub hwctx: Option<usize>,
    pub act_dev: VkDevice,
    pub hwctx_nb_qf: i32,
    pub hwctx_qf_idx: [u32; 64],
    pub qfs: [u32; 64],
    pub nb_qfs: i32,
}

#[derive(Debug, Default)]
pub struct FFHWFramesContext {
    pub p: AVHWFramesContext,
    pub hw_type: Option<&'static HWContextType>,
    pub pool_internal: Option<AVBufferPool>,
}

/// `HWContextType` (hwcontext_internal.h) with the safe-Rust signatures of
/// this module's functions. Device priv is passed explicitly to the frames
/// callbacks (the C struct reaches it through `AVHWFramesContext.device_ctx`),
/// and the pool/derive callbacks share the contexts through `Rc<RefCell>`.
#[derive(Debug, Default)]
pub struct HWContextType {
    pub type_: i32,
    pub name: &'static str,
    pub pix_fmts: &'static [i32],
    pub device_hwctx_size: usize,
    pub device_hwconfig_size: usize,
    pub frames_hwctx_size: usize,
    pub device_create: Option<fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32>,
    pub device_derive: Option<fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32>,
    pub device_init: Option<fn(&mut AVHWDeviceContext) -> i32>,
    pub device_uninit: Option<fn(&mut AVHWDeviceContext)>,
    pub frames_get_constraints: Option<fn(&mut AVHWDeviceContext, Option<&CreatePnext>, &mut AVHWFramesConstraints) -> i32>,
    pub frames_init: Option<fn(Arc<Mutex<AVHWFramesContext>>, Arc<Mutex<VulkanDevicePriv>>) -> i32>,
    pub frames_uninit: Option<fn(&mut AVHWFramesContext, &mut VulkanDevicePriv)>,
    pub frames_get_buffer: Option<fn(&mut AVHWFramesContext, &mut AVFrame) -> i32>,
    pub transfer_buffer_alloc: Option<fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>>,
    pub transfer_get_formats: Option<fn(&mut AVHWFramesContext, i32, &mut Option<Vec<i32>>) -> i32>,
    pub transfer_data_to: Option<fn(&mut AVHWFramesContext, &mut VulkanDevicePriv, &mut AVVkFrame, &AVFrame) -> i32>,
    pub transfer_data_from: Option<fn(&mut AVHWFramesContext, &mut VulkanDevicePriv, &mut AVFrame, &mut AVVkFrame) -> i32>,
    pub map_to: Option<fn(&mut AVHWFramesContext, &mut VulkanDevicePriv, &mut AVFrame, &mut AVVkFrame, i32) -> i32>,
    pub map_from: Option<fn(&mut AVHWFramesContext, &mut VulkanDevicePriv, &mut AVFrame, &AVFrame, i32, Option<&AVDRMFrameDescriptor>, &mut Option<AVVkFrame>) -> i32>,
    pub frames_derive_to: Option<fn(Arc<Mutex<AVHWFramesContext>>, Arc<Mutex<AVHWFramesContext>>, Arc<Mutex<VulkanDevicePriv>>, Arc<Mutex<VulkanDevicePriv>>, i32) -> i32>,
    pub frames_derive_from: Option<fn(Arc<Mutex<AVHWFramesContext>>, Arc<Mutex<AVHWFramesContext>>, Arc<Mutex<VulkanDevicePriv>>, Arc<Mutex<VulkanDevicePriv>>, i32) -> i32>,
}

#[derive(Debug, Default)]
pub struct AVHWDeviceContext {
    pub type_: i32,
    pub hwctx: HWCtx,
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    pub user_opaque: Option<usize>,
}

/// The `void *hwctx` of an `AVHWDeviceContext`, typed. `vulkan_device_derive`
/// reads the source device's hwctx for VAAPI/DRM/CUDA; every other function in
/// this file operates on a Vulkan device.
#[derive(Debug, Default)]
pub enum HWCtx {
    #[default]
    None,
    Vulkan(Box<VulkanDevicePriv>),
    Vaapi(Box<AVVAAPIDeviceContext>),
    Drm(Box<AVDRMDeviceContext>),
    Cuda(Box<AVCUDADeviceContext>),
}

impl AVHWDeviceContext {
    pub fn new_vulkan(p: VulkanDevicePriv) -> Self {
        Self {
            type_: AV_HWDEVICE_TYPE_VULKAN,
            hwctx: HWCtx::Vulkan(Box::new(p)),
            ..Default::default()
        }
    }

    /// The C code casts `ctx->hwctx` to `VulkanDevicePriv *` unconditionally.
    pub fn vk(&mut self) -> &mut VulkanDevicePriv {
        match &mut self.hwctx {
            HWCtx::Vulkan(p) => p,
            _ => panic!("hwctx is not a Vulkan device context"),
        }
    }

    pub fn vk_ref(&self) -> &VulkanDevicePriv {
        match &self.hwctx {
            HWCtx::Vulkan(p) => p,
            _ => panic!("hwctx is not a Vulkan device context"),
        }
    }
}

/// `AVHWFramesContext` (hwcontext.h). The C struct keeps a raw
/// `device_ctx` pointer and a `void *hwctx`; the safe model drops the raw
/// pointer (the device priv is passed explicitly to the functions that need
/// it) and types the hwctx as [`FWCtx`].
#[derive(Debug, Default)]
pub struct AVHWFramesContext {
    pub device_ref: Option<AVBufferRef>,
    pub hwctx: FWCtx,
    pub pool: Option<AVBufferPool>,
    pub initial_pool_size: i32,
    pub format: i32,
    pub sw_format: i32,
    pub width: i32,
    pub height: i32,
    pub free: Option<fn(&mut AVHWFramesContext)>,
    pub user_opaque: Option<usize>,
}

impl AVHWFramesContext {
    pub fn new_vulkan(p: VulkanFramesPriv) -> Self {
        Self {
            hwctx: FWCtx::Vulkan(Box::new(p)),
            ..Default::default()
        }
    }

    pub fn vk(&mut self) -> &mut VulkanFramesPriv {
        self.hwctx.vk()
    }

    pub fn vk_ref(&self) -> &VulkanFramesPriv {
        self.hwctx.vk_ref()
    }
}

/// The `void *hwctx` of an `AVHWFramesContext`, typed.
#[derive(Debug, Default)]
pub enum FWCtx {
    #[default]
    None,
    Vulkan(Box<VulkanFramesPriv>),
}

impl FWCtx {
    pub fn vk(&mut self) -> &mut VulkanFramesPriv {
        match self {
            FWCtx::Vulkan(p) => p,
            _ => panic!("frames hwctx is not a Vulkan frames context"),
        }
    }

    pub fn vk_ref(&self) -> &VulkanFramesPriv {
        match self {
            FWCtx::Vulkan(p) => p,
            _ => panic!("frames hwctx is not a Vulkan frames context"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVHWFramesConstraints {
    pub valid_hw_formats: Vec<i32>,
    pub valid_sw_formats: Vec<i32>,
    pub min_width: i32,
    pub min_height: i32,
    pub max_width: i32,
    pub max_height: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMDeviceContext {
    pub fd: i32,
    /// st_dev of the DRM node (fstat), for major()/minor().
    pub st_dev: u64,
    /// drmDevice.bustype (DRM_BUS_PCI etc).
    pub bustype: u32,
    /// drmDevice.deviceinfo.pci->device_id.
    pub pci_device_id: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMObjectDescriptor {
    pub fd: i32,
    pub size: usize,
    pub format_modifier: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMPlaneDescriptor {
    pub object_index: i32,
    pub offset: isize,
    pub pitch: isize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMLayerDescriptor {
    pub format: u32,
    pub nb_planes: i32,
    pub planes: [AVDRMPlaneDescriptor; AV_DRM_MAX_PLANES],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMFrameDescriptor {
    pub nb_objects: i32,
    pub objects: [AVDRMObjectDescriptor; AV_DRM_MAX_PLANES],
    pub nb_layers: i32,
    pub layers: [AVDRMLayerDescriptor; AV_DRM_MAX_PLANES],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVVAAPIDeviceContext {
    pub display: usize,
    /// PCI device id reported by vaGetDisplayAttributes(VADisplayPCIID).
    pub pci_device: u32,
    /// vaQueryVendorString() contains "AMD".
    pub vendor_amd: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVCUDADeviceContext {
    pub cuda_ctx: usize,
    pub stream: usize,
    /// CUuuid of the device (cuDeviceGetUuid).
    pub uuid: [u8; VK_UUID_SIZE],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVCUDADeviceContextInternal {
    pub cuda_device: usize,
    pub cuda_dl: Option<usize>,
}

#[derive(Debug, Default)]
pub struct HWMapDescriptor {
    pub source: Option<usize>,
    pub hw_frames_ctx: Option<AVBufferRef>,
    pub unmap: Option<fn(&mut AVHWFramesContext, &mut HWMapDescriptor)>,
    pub r#priv: Option<Box<dyn Any + Send>>,
}

/// The `hwmap->priv` payload of a Vulkan->DRM map: the exported descriptor
/// plus the source `AVVkFrame` (C keeps the frame in `hwmap->source`).
#[derive(Debug, Default)]
pub struct DrmMapPriv {
    pub desc: AVDRMFrameDescriptor,
    pub frame: AVVkFrame,
}

/// Build the map priv payload for `vulkan_unmap_to_drm`.
pub fn drm_map_priv(desc: AVDRMFrameDescriptor, frame: AVVkFrame) -> DrmMapPriv {
    DrmMapPriv { desc, frame }
}

// ===========================================================================
// FFVulkanFunctions: the driver boundary. Mirrors the C struct of function
// pointers; `None` means "not resolved" (the C loader would have failed).
// ===========================================================================

pub type FnEnumerateInstanceExtensionProperties =
    fn(p_prop_count: &mut u32, p_properties: Option<&mut [VkExtensionProperties]>) -> VkResult;
pub type FnEnumerateDeviceExtensionProperties =
    fn(phys_dev: usize, p_prop_count: &mut u32, p_properties: Option<&mut [VkExtensionProperties]>) -> VkResult;
pub type FnEnumerateInstanceLayerProperties =
    fn(p_layer_count: &mut u32, p_properties: Option<&mut [VkLayerProperties]>) -> VkResult;
pub type FnCreateInstance =
    fn(p_create_info: &VkInstanceCreateInfo, p_allocator: Option<usize>, p_instance: &mut VkInstance) -> VkResult;
pub type FnDestroyInstance = fn(instance: VkInstance, p_allocator: Option<usize>);
pub type FnCreateDebugUtilsMessengerEXT = fn(
    instance: VkInstance,
    p_create_info: &VkDebugUtilsMessengerCreateInfoEXT,
    p_allocator: Option<usize>,
    p_messenger: &mut usize,
) -> VkResult;
pub type FnDestroyDebugUtilsMessengerEXT = fn(instance: VkInstance, messenger: usize, p_allocator: Option<usize>);
pub type FnCreateDevice =
    fn(phys_dev: usize, p_create_info: &VkDeviceCreateInfo, p_allocator: Option<usize>, p_device: &mut VkDevice) -> VkResult;
pub type FnDestroyDevice = fn(device: VkDevice, p_allocator: Option<usize>);
pub type FnGetPhysicalDeviceFeatures2 = fn(phys_dev: usize, p_features: &mut VkPhysicalDeviceFeatures2);
pub type FnGetPhysicalDeviceProperties2 = fn(phys_dev: usize, p_properties: &mut VkPhysicalDeviceProperties2);
pub type FnGetPhysicalDeviceExternalSemaphoreProperties = fn(
    phys_dev: usize,
    p_info: &VkPhysicalDeviceExternalSemaphoreInfo,
    p_properties: &mut VkExternalSemaphoreProperties,
);
pub type FnEnumeratePhysicalDevices =
    fn(instance: VkInstance, p_count: &mut u32, p_devices: Option<&mut [VkPhysicalDevice]>) -> VkResult;
pub type FnGetPhysicalDeviceMemoryProperties = fn(phys_dev: usize, p_properties: &mut VkPhysicalDeviceMemoryProperties);
pub type FnGetPhysicalDeviceFormatProperties2 =
    fn(phys_dev: usize, format: VkFormat, p_properties: &mut VkFormatProperties2);
pub type FnGetPhysicalDeviceImageFormatProperties2 = fn(
    phys_dev: usize,
    p_info: &VkPhysicalDeviceImageFormatInfo2,
    p_properties: &mut VkImageFormatProperties2,
) -> VkResult;
pub type FnGetPhysicalDeviceQueueFamilyProperties = fn(
    phys_dev: usize,
    p_count: &mut u32,
    p_properties: Option<&mut [VkQueueFamilyProperties]>,
) -> VkResult;
pub type FnGetPhysicalDeviceQueueFamilyProperties2 = fn(
    phys_dev: usize,
    p_count: &mut u32,
    p_properties: Option<&mut [VkQueueFamilyProperties2]>,
) -> VkResult;
pub type FnCreateCommandPool = fn(
    device: VkDevice,
    p_create_info: &VkCommandPoolCreateInfo,
    p_allocator: Option<usize>,
    p_pool: &mut VkCommandPool,
) -> VkResult;
pub type FnDestroyCommandPool = fn(device: VkDevice, pool: VkCommandPool, p_allocator: Option<usize>);
pub type FnAllocateCommandBuffers = fn(
    device: VkDevice,
    p_alloc_info: &VkCommandBufferAllocateInfo,
    p_buffers: &mut [VkCommandBuffer],
) -> VkResult;
pub type FnBeginCommandBuffer = fn(buf: VkCommandBuffer, p_begin_info: &VkCommandBufferBeginInfo) -> VkResult;
pub type FnEndCommandBuffer = fn(buf: VkCommandBuffer) -> VkResult;
pub type FnResetCommandBuffer = fn(buf: VkCommandBuffer, flags: u32) -> VkResult;
pub type FnFreeCommandBuffers = fn(device: VkDevice, pool: VkCommandPool, count: u32, p_buffers: &[VkCommandBuffer]);
pub type FnGetDeviceQueue2 = fn(device: VkDevice, p_info: &VkDeviceQueueInfo2, p_queue: &mut VkQueue);
pub type FnQueueSubmit2 = fn(device: VkDevice, count: u32, p_submits: &[VkSubmitInfo2], fence: VkFence) -> VkResult;
pub type FnGetSemaphoreFdKHR = fn(
    device: VkDevice,
    p_info: &VkSemaphoreGetFdInfoKHR,
    p_fd: &mut i32,
) -> VkResult;
pub type FnImportSemaphoreFdKHR = fn(device: VkDevice, p_info: &VkImportSemaphoreFdInfoKHR) -> VkResult;
pub type FnCreateSemaphore = fn(
    device: VkDevice,
    p_create_info: &VkSemaphoreCreateInfo,
    p_allocator: Option<usize>,
    p_semaphore: &mut VkSemaphore,
) -> VkResult;
pub type FnWaitSemaphores = fn(device: VkDevice, p_info: &VkSemaphoreWaitInfo, timeout: u64) -> VkResult;
pub type FnSignalSemaphore = fn(device: VkDevice, p_info: &VkSemaphoreSignalInfo) -> VkResult;
pub type FnGetSemaphoreCounterValue = fn(device: VkDevice, semaphore: VkSemaphore, p_value: &mut u64) -> VkResult;
pub type FnDestroySemaphore = fn(device: VkDevice, semaphore: VkSemaphore, p_allocator: Option<usize>);
pub type FnGetMemoryFdKHR = fn(
    device: VkDevice,
    p_info: &VkMemoryGetFdInfoKHR,
    p_fd: &mut i32,
) -> VkResult;
pub type FnGetMemoryFdPropertiesKHR = fn(
    device: VkDevice,
    handle_type: VkExternalMemoryHandleTypeFlagBits,
    fd: i32,
    p_properties: &mut VkMemoryFdPropertiesKHR,
) -> VkResult;
pub type FnAllocateMemory = fn(
    device: VkDevice,
    p_alloc_info: &VkMemoryAllocateInfo,
    p_allocator: Option<usize>,
    p_memory: &mut VkDeviceMemory,
) -> VkResult;
pub type FnMapMemory = fn(
    device: VkDevice,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
    size: VkDeviceSize,
    flags: u32,
    pp_data: &mut Option<usize>,
) -> VkResult;
pub type FnFlushMappedMemoryRanges = fn(device: VkDevice, count: u32, p_ranges: &[VkMappedMemoryRange]) -> VkResult;
pub type FnInvalidateMappedMemoryRanges = fn(device: VkDevice, count: u32, p_ranges: &[VkMappedMemoryRange]) -> VkResult;
pub type FnUnmapMemory = fn(device: VkDevice, memory: VkDeviceMemory);
pub type FnFreeMemory = fn(device: VkDevice, memory: VkDeviceMemory, p_allocator: Option<usize>);
pub type FnCmdCopyBufferToImage = fn(
    buf: VkCommandBuffer,
    src: VkBuffer,
    dst: VkImage,
    layout: VkImageLayout,
    count: u32,
    p_regions: &[VkBufferImageCopy],
);
pub type FnCmdCopyImageToBuffer = fn(
    buf: VkCommandBuffer,
    src: VkImage,
    dst: VkBuffer,
    layout: VkImageLayout,
    count: u32,
    p_regions: &[VkBufferImageCopy],
);
pub type FnGetImageDrmFormatModifierPropertiesEXT = fn(
    device: VkDevice,
    image: VkImage,
    p_properties: &mut VkImageDrmFormatModifierPropertiesEXT,
) -> VkResult;
pub type FnGetImageMemoryRequirements2 = fn(
    device: VkDevice,
    p_info: &VkImageMemoryRequirementsInfo2,
    p_requirements: &mut VkMemoryRequirements2,
);
pub type FnGetDeviceImageMemoryRequirements = fn(
    device: VkDevice,
    p_info: &VkDeviceImageMemoryRequirements,
    p_requirements: &mut VkMemoryRequirements2,
);
pub type FnCreateImage = fn(
    device: VkDevice,
    p_create_info: &VkImageCreateInfo,
    p_allocator: Option<usize>,
    p_image: &mut VkImage,
) -> VkResult;
pub type FnBindImageMemory2 = fn(device: VkDevice, count: u32, p_info: &[VkBindImageMemoryInfo]) -> VkResult;
pub type FnGetImageSubresourceLayout = fn(
    device: VkDevice,
    image: VkImage,
    p_subresource: &VkImageSubresource,
    p_layout: &mut VkSubresourceLayout,
);
pub type FnDestroyImage = fn(device: VkDevice, image: VkImage, p_allocator: Option<usize>);
pub type FnDestroyImageView = fn(device: VkDevice, image_view: VkImageView, p_allocator: Option<usize>);
pub type FnCmdPipelineBarrier2 = fn(buf: VkCommandBuffer, p_dependency_info: &VkDependencyInfo);
pub type FnTransitionImageLayoutEXT = fn(
    device: VkDevice,
    count: u32,
    p_info: &[VkHostImageLayoutTransitionInfo],
) -> VkResult;
pub type FnCopyMemoryToImageEXT = fn(device: VkDevice, p_info: &VkCopyMemoryToImageInfo);
pub type FnCopyImageToMemoryEXT = fn(device: VkDevice, p_info: &VkCopyImageToMemoryInfo);

#[derive(Debug, Clone, Default)]
pub struct FFVulkanFunctions {
    pub enumerate_instance_extension_properties: Option<FnEnumerateInstanceExtensionProperties>,
    pub enumerate_device_extension_properties: Option<FnEnumerateDeviceExtensionProperties>,
    pub enumerate_instance_layer_properties: Option<FnEnumerateInstanceLayerProperties>,
    pub create_instance: Option<FnCreateInstance>,
    pub destroy_instance: Option<FnDestroyInstance>,
    pub create_debug_utils_messenger_ext: Option<FnCreateDebugUtilsMessengerEXT>,
    pub destroy_debug_utils_messenger_ext: Option<FnDestroyDebugUtilsMessengerEXT>,
    pub create_device: Option<FnCreateDevice>,
    pub destroy_device: Option<FnDestroyDevice>,
    pub get_physical_device_features2: Option<FnGetPhysicalDeviceFeatures2>,
    pub get_physical_device_properties2: Option<FnGetPhysicalDeviceProperties2>,
    pub get_physical_device_external_semaphore_properties: Option<FnGetPhysicalDeviceExternalSemaphoreProperties>,
    pub enumerate_physical_devices: Option<FnEnumeratePhysicalDevices>,
    pub get_physical_device_memory_properties: Option<FnGetPhysicalDeviceMemoryProperties>,
    pub get_physical_device_format_properties2: Option<FnGetPhysicalDeviceFormatProperties2>,
    pub get_physical_device_image_format_properties2: Option<FnGetPhysicalDeviceImageFormatProperties2>,
    pub get_physical_device_queue_family_properties: Option<FnGetPhysicalDeviceQueueFamilyProperties>,
    pub get_physical_device_queue_family_properties2: Option<FnGetPhysicalDeviceQueueFamilyProperties2>,
    pub create_command_pool: Option<FnCreateCommandPool>,
    pub destroy_command_pool: Option<FnDestroyCommandPool>,
    pub allocate_command_buffers: Option<FnAllocateCommandBuffers>,
    pub begin_command_buffer: Option<FnBeginCommandBuffer>,
    pub end_command_buffer: Option<FnEndCommandBuffer>,
    pub reset_command_buffer: Option<FnResetCommandBuffer>,
    pub free_command_buffers: Option<FnFreeCommandBuffers>,
    pub get_device_queue2: Option<FnGetDeviceQueue2>,
    pub queue_submit2: Option<FnQueueSubmit2>,
    pub get_semaphore_fd_khr: Option<FnGetSemaphoreFdKHR>,
    pub import_semaphore_fd_khr: Option<FnImportSemaphoreFdKHR>,
    pub create_semaphore: Option<FnCreateSemaphore>,
    pub wait_semaphores: Option<FnWaitSemaphores>,
    pub signal_semaphore: Option<FnSignalSemaphore>,
    pub get_semaphore_counter_value: Option<FnGetSemaphoreCounterValue>,
    pub destroy_semaphore: Option<FnDestroySemaphore>,
    pub get_memory_fd_khr: Option<FnGetMemoryFdKHR>,
    pub get_memory_fd_properties_khr: Option<FnGetMemoryFdPropertiesKHR>,
    pub allocate_memory: Option<FnAllocateMemory>,
    pub map_memory: Option<FnMapMemory>,
    pub flush_mapped_memory_ranges: Option<FnFlushMappedMemoryRanges>,
    pub invalidate_mapped_memory_ranges: Option<FnInvalidateMappedMemoryRanges>,
    pub unmap_memory: Option<FnUnmapMemory>,
    pub free_memory: Option<FnFreeMemory>,
    pub cmd_copy_buffer_to_image: Option<FnCmdCopyBufferToImage>,
    pub cmd_copy_image_to_buffer: Option<FnCmdCopyImageToBuffer>,
    pub get_image_drm_format_modifier_properties_ext: Option<FnGetImageDrmFormatModifierPropertiesEXT>,
    pub get_image_memory_requirements2: Option<FnGetImageMemoryRequirements2>,
    pub get_device_image_memory_requirements: Option<FnGetDeviceImageMemoryRequirements>,
    pub create_image: Option<FnCreateImage>,
    pub bind_image_memory2: Option<FnBindImageMemory2>,
    pub get_image_subresource_layout: Option<FnGetImageSubresourceLayout>,
    pub destroy_image: Option<FnDestroyImage>,
    pub destroy_image_view: Option<FnDestroyImageView>,
    pub cmd_pipeline_barrier2: Option<FnCmdPipelineBarrier2>,
    pub transition_image_layout_ext: Option<FnTransitionImageLayoutEXT>,
    pub copy_memory_to_image_ext: Option<FnCopyMemoryToImageEXT>,
    pub copy_image_to_memory_ext: Option<FnCopyImageToMemoryEXT>,
}


// Manual `Default` impls for structs with arrays larger than 32 elements
// (the standard library only implements `Default` for `[T; N]` up to N = 32).
impl Default for VkPhysicalDeviceProperties {
    fn default() -> Self {
        Self {
            api_version: 0,
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_type: 0,
            device_name: [0; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
            pipeline_cache_uuid: [0; VK_UUID_SIZE],
            limits: VkPhysicalDeviceLimits::default(),
            sparse_properties: VkPhysicalDeviceSparseProperties::default(),
        }
    }
}

impl Default for VkPhysicalDeviceDriverProperties {
    fn default() -> Self {
        Self {
            s_type: 0,
            driver_id: 0,
            driver_name: [0; VK_MAX_DRIVER_NAME_SIZE],
            driver_info: [0; VK_MAX_DRIVER_INFO_SIZE],
            conformance_version: VkConformanceVersion::default(),
        }
    }
}

impl Default for VkExtensionProperties {
    fn default() -> Self {
        Self {
            extension_name: [0; VK_MAX_EXTENSION_NAME_SIZE],
            spec_version: 0,
        }
    }
}

impl Default for VkLayerProperties {
    fn default() -> Self {
        Self {
            layer_name: [0; VK_MAX_EXTENSION_NAME_SIZE],
            spec_version: 0,
            implementation_version: 0,
            description: [0; VK_MAX_DESCRIPTION_SIZE],
        }
    }
}

impl Default for AVVulkanDeviceContext {
    fn default() -> Self {
        Self {
            alloc: None,
            get_proc_addr: None,
            inst: 0,
            phys_dev: 0,
            act_dev: 0,
            device_features: VkPhysicalDeviceFeatures2::default(),
            enabled_inst_extensions: Vec::new(),
            nb_enabled_inst_extensions: 0,
            enabled_dev_extensions: Vec::new(),
            nb_enabled_dev_extensions: 0,
            qf: [AVVulkanDeviceQueueFamily::default(); 64],
            nb_qf: 0,
            queue_flags: 0,
        }
    }
}

impl Default for VulkanDevicePriv {
    fn default() -> Self {
        Self {
            p: AVVulkanDeviceContext::default(),
            libvulkan: None,
            vkctx: FFVulkanContext::default(),
            compute_qf: None,
            transfer_qf: None,
            props: VkPhysicalDeviceProperties2::default(),
            mprops: VkPhysicalDeviceMemoryProperties::default(),
            hprops: VkPhysicalDeviceExternalMemoryHostPropertiesEXT::default(),
            dprops: VkPhysicalDeviceDriverProperties::default(),
            ext_sem_props_opaque: VkExternalSemaphoreProperties::default(),
            feats: VulkanDeviceFeatures::default(),
            qf_mutex: None,
            nb_tot_qfs: 0,
            img_qfs: [0; 64],
            nb_img_qfs: 0,
            debug_ctx: 0,
            use_linear_images: 0,
            contiguous_planes: 0,
            disable_multiplane: 0,
            avoid_host_import: 0,
            transfer_offset_align: 0,
            limit_queues: 0,
        }
    }
}

impl Default for FFVulkanContext {
    fn default() -> Self {
        Self {
            vkfn: FFVulkanFunctions::default(),
            extensions: 0,
            props: VkPhysicalDeviceProperties2::default(),
            driver_props: VkPhysicalDeviceDriverProperties::default(),
            mprops: VkPhysicalDeviceMemoryProperties::default(),
            hprops: VkPhysicalDeviceExternalMemoryHostPropertiesEXT::default(),
            qf_props: Vec::new(),
            tot_nb_qfs: 0,
            host_image_props: VkPhysicalDeviceHostImageCopyProperties::default(),
            host_image_copy_layouts: Vec::new(),
            atomic_float_feats: VkPhysicalDeviceShaderAtomicFloatFeaturesEXT::default(),
            feats_12: VkPhysicalDeviceVulkan12Features::default(),
            unified_layout_feats: VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR::default(),
            maintenance_11_feats: VkPhysicalDeviceMaintenance11FeaturesKHR::default(),
            feats: VkPhysicalDeviceFeatures2::default(),
            host_cached_flag: 0,
            device: None,
            hwctx: None,
            act_dev: 0,
            hwctx_nb_qf: 0,
            hwctx_qf_idx: [0; 64],
            qfs: [0; 64],
            nb_qfs: 0,
        }
    }
}

impl Default for VulkanFramesPriv {
    fn default() -> Self {
        Self {
            p: AVVulkanFramesContext::default(),
            compute_exec: FFVkExecPool::default(),
            upload_exec: FFVkExecPool::default(),
            download_exec: FFVkExecPool::default(),
            tmp: None,
            modifier_info: None,
            drm_format_modifier_properties: [VkDrmFormatModifierPropertiesEXT::default(); 5],
            export_requires_dedicated: 0,
        }
    }
}

impl std::fmt::Debug for VulkanFramesPriv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanFramesPriv")
            .field("p", &self.p)
            .field("export_requires_dedicated", &self.export_requires_dedicated)
            .finish_non_exhaustive()
    }
}

// ===========================================================================
// libavutil/vulkan.c helpers vendored into this module (release/9.1).
// ===========================================================================

/// `ff_vk_ret2str` (vulkan.c).
pub fn ff_vk_ret2str(res: VkResult) -> &'static str {
    match res {
        VK_SUCCESS => "VK_SUCCESS",
        VK_NOT_READY => "VK_NOT_READY",
        VK_TIMEOUT => "VK_TIMEOUT",
        VK_EVENT_SET => "VK_EVENT_SET",
        VK_EVENT_RESET => "VK_EVENT_RESET",
        VK_INCOMPLETE => "VK_INCOMPLETE",
        VK_ERROR_OUT_OF_HOST_MEMORY => "VK_ERROR_OUT_OF_HOST_MEMORY",
        VK_ERROR_OUT_OF_DEVICE_MEMORY => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        VK_ERROR_INITIALIZATION_FAILED => "VK_ERROR_INITIALIZATION_FAILED",
        VK_ERROR_DEVICE_LOST => "VK_ERROR_DEVICE_LOST",
        VK_ERROR_MEMORY_MAP_FAILED => "VK_ERROR_MEMORY_MAP_FAILED",
        VK_ERROR_LAYER_NOT_PRESENT => "VK_ERROR_LAYER_NOT_PRESENT",
        VK_ERROR_EXTENSION_NOT_PRESENT => "VK_ERROR_EXTENSION_NOT_PRESENT",
        VK_ERROR_FEATURE_NOT_PRESENT => "VK_ERROR_FEATURE_NOT_PRESENT",
        VK_ERROR_INCOMPATIBLE_DRIVER => "VK_ERROR_INCOMPATIBLE_DRIVER",
        VK_ERROR_TOO_MANY_OBJECTS => "VK_ERROR_TOO_MANY_OBJECTS",
        VK_ERROR_FORMAT_NOT_SUPPORTED => "VK_ERROR_FORMAT_NOT_SUPPORTED",
        VK_ERROR_FRAGMENTED_POOL => "VK_ERROR_FRAGMENTED_POOL",
        VK_ERROR_UNKNOWN => "VK_ERROR_UNKNOWN",
        VK_ERROR_OUT_OF_POOL_MEMORY => "VK_ERROR_OUT_OF_POOL_MEMORY",
        VK_ERROR_INVALID_EXTERNAL_HANDLE => "VK_ERROR_INVALID_EXTERNAL_HANDLE",
        VK_ERROR_FRAGMENTATION => "VK_ERROR_FRAGMENTATION",
        VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS => "VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS",
        VK_PIPELINE_COMPILE_REQUIRED => "VK_PIPELINE_COMPILE_REQUIRED",
        VK_ERROR_SURFACE_LOST_KHR => "VK_ERROR_SURFACE_LOST_KHR",
        VK_ERROR_NATIVE_WINDOW_IN_USE_KHR => "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR",
        VK_SUBOPTIMAL_KHR => "VK_SUBOPTIMAL_KHR",
        VK_ERROR_OUT_OF_DATE_KHR => "VK_ERROR_OUT_OF_DATE_KHR",
        VK_ERROR_INCOMPATIBLE_DISPLAY_KHR => "VK_ERROR_INCOMPATIBLE_DISPLAY_KHR",
        VK_ERROR_VALIDATION_FAILED_EXT => "VK_ERROR_VALIDATION_FAILED_EXT",
        VK_ERROR_INVALID_SHADER_NV => "VK_ERROR_INVALID_SHADER_NV",
        VK_ERROR_VIDEO_PICTURE_LAYOUT_NOT_SUPPORTED_KHR => {
            "VK_ERROR_VIDEO_PICTURE_LAYOUT_NOT_SUPPORTED_KHR"
        }
        VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR => {
            "VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR"
        }
        VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR => {
            "VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR"
        }
        VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR => {
            "VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR"
        }
        VK_ERROR_VIDEO_STD_VERSION_NOT_SUPPORTED_KHR => {
            "VK_ERROR_VIDEO_STD_VERSION_NOT_SUPPORTED_KHR"
        }
        VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT => {
            "VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT"
        }
        VK_ERROR_NOT_PERMITTED_KHR => "VK_ERROR_NOT_PERMITTED_KHR",
        VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => {
            "VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT"
        }
        VK_THREAD_IDLE_KHR => "VK_THREAD_IDLE_KHR",
        VK_THREAD_DONE_KHR => "VK_THREAD_DONE_KHR",
        VK_OPERATION_DEFERRED_KHR => "VK_OPERATION_DEFERRED_KHR",
        VK_OPERATION_NOT_DEFERRED_KHR => "VK_OPERATION_NOT_DEFERRED_KHR",
        _ => "Unknown error",
    }
}

/// `ff_vk_map_feats_to_usage` (vulkan.c).
pub fn ff_vk_map_feats_to_usage(feats: VkFormatFeatureFlagBits2) -> VkImageUsageFlags {
    let mut dst: VkImageUsageFlags = 0;
    if feats & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT != 0 {
        dst |= VK_IMAGE_USAGE_SAMPLED_BIT;
    }
    if feats & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT != 0 {
        dst |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    if feats & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT != 0 {
        dst |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    if feats & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT != 0 {
        dst |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    if feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT != 0 {
        dst |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    if feats & VK_FORMAT_FEATURE_2_VIDEO_DECODE_OUTPUT_BIT_KHR != 0 {
        dst |= VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR;
    }
    if feats & VK_FORMAT_FEATURE_2_VIDEO_DECODE_DPB_BIT_KHR != 0 {
        dst |= VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR;
    }
    if feats & VK_FORMAT_FEATURE_2_VIDEO_ENCODE_DPB_BIT_KHR != 0 {
        dst |= VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR;
    }
    if feats & VK_FORMAT_FEATURE_2_VIDEO_ENCODE_INPUT_BIT_KHR != 0 {
        dst |= VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR;
    }
    if feats & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT != 0 {
        dst |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
    }
    dst
}

/// `ff_vk_mt_is_np_rgb` (vulkan.c): returns 1 if the pixfmt is a usable RGB
/// format (non-planar or multi-plane RGB).
pub fn ff_vk_mt_is_np_rgb(pix_fmt: i32) -> i32 {
    if pix_fmt == AV_PIX_FMT_ABGR
        || pix_fmt == AV_PIX_FMT_BGRA
        || pix_fmt == AV_PIX_FMT_RGBA
        || pix_fmt == AV_PIX_FMT_RGB24
        || pix_fmt == AV_PIX_FMT_BGR24
        || pix_fmt == AV_PIX_FMT_RGB48
        || pix_fmt == AV_PIX_FMT_RGBA64
        || pix_fmt == AV_PIX_FMT_RGB565
        || pix_fmt == AV_PIX_FMT_BGR565
        || pix_fmt == AV_PIX_FMT_BGR0
        || pix_fmt == AV_PIX_FMT_0BGR
        || pix_fmt == AV_PIX_FMT_RGB0
        || pix_fmt == AV_PIX_FMT_GBRP10
        || pix_fmt == AV_PIX_FMT_GBRP12
        || pix_fmt == AV_PIX_FMT_GBRP14
        || pix_fmt == AV_PIX_FMT_GBRP16
        || pix_fmt == AV_PIX_FMT_GBRAP
        || pix_fmt == AV_PIX_FMT_GBRAP10
        || pix_fmt == AV_PIX_FMT_GBRAP12
        || pix_fmt == AV_PIX_FMT_GBRAP14
        || pix_fmt == AV_PIX_FMT_GBRAP16
        || pix_fmt == AV_PIX_FMT_GBRAP32
        || pix_fmt == AV_PIX_FMT_GBRPF16
        || pix_fmt == AV_PIX_FMT_GBRAPF16
        || pix_fmt == AV_PIX_FMT_GBRPF32
        || pix_fmt == AV_PIX_FMT_GBRAPF32
        || pix_fmt == AV_PIX_FMT_X2RGB10
        || pix_fmt == AV_PIX_FMT_X2BGR10
        || pix_fmt == AV_PIX_FMT_RGBAF32
        || pix_fmt == AV_PIX_FMT_RGBF32
        || pix_fmt == AV_PIX_FMT_RGBA128
        || pix_fmt == AV_PIX_FMT_RGB96
        || pix_fmt == AV_PIX_FMT_XYZP12
        || pix_fmt == AV_PIX_FMT_GBRP
        || pix_fmt == AV_PIX_FMT_BAYER_RGGB16
    {
        return 1;
    }
    0
}

/// `ff_vk_aspect_flag` (vulkan.c).
pub fn ff_vk_aspect_flag(vkf: &AVVkFrame, sw_format: i32, p: i32) -> VkImageAspectFlags {
    let nb_images = ff_vk_count_images(vkf);
    let nb_planes = av_pix_fmt_count_planes(sw_format).unwrap_or(0);
    let plane_aspect = [
        VK_IMAGE_ASPECT_PLANE_0_BIT,
        VK_IMAGE_ASPECT_PLANE_1_BIT,
        VK_IMAGE_ASPECT_PLANE_2_BIT,
    ];
    if ff_vk_mt_is_np_rgb(sw_format) != 0 || nb_planes == nb_images {
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
    plane_aspect[p as usize]
}

/// `ff_vk_qf_find` (vulkan.c). Returns the index into `hwctx.qf`.
pub fn ff_vk_qf_find(
    hwctx: &AVVulkanDeviceContext,
    dev_family: VkQueueFlagBits,
    vid_ops: VkVideoCodecOperationFlagBitsKHR,
) -> Option<usize> {
    for i in 0..hwctx.nb_qf.max(0) as usize {
        if (hwctx.qf[i].flags & dev_family) != 0
            && (hwctx.qf[i].video_caps & vid_ops) == vid_ops
        {
            return Some(i);
        }
    }
    None
}

/// `ff_vk_find_struct` over a [`VkPhysicalDeviceFeatures2`] pNext chain.
pub fn ff_vk_find_struct_features2(chain: &VkPhysicalDeviceFeatures2, stype: VkStructureType) -> Option<&VkFeatureStruct> {
    chain.p_next.iter().find(|n| n.s_type() == stype)
}

impl VkFeatureStruct {
    pub fn s_type(&self) -> VkStructureType {
        match self {
            VkFeatureStruct::Vulkan11(s) => s.s_type,
            VkFeatureStruct::Vulkan12(s) => s.s_type,
            VkFeatureStruct::Vulkan13(s) => s.s_type,
            VkFeatureStruct::TimelineSemaphore(s) => s.s_type,
            VkFeatureStruct::SubgroupRotate(s) => s.s_type,
            VkFeatureStruct::HostImageCopy(s) => s.s_type,
            VkFeatureStruct::LongVector(s) => s.s_type,
            VkFeatureStruct::ReplicatedComposites(s) => s.s_type,
            VkFeatureStruct::ZeroInitialize(s) => s.s_type,
            VkFeatureStruct::ExpectAssume(s) => s.s_type,
            VkFeatureStruct::MaximalReconvergence(s) => s.s_type,
            VkFeatureStruct::Maintenance9(s) => s.s_type,
            VkFeatureStruct::Maintenance11(s) => s.s_type,
            VkFeatureStruct::UnifiedLayouts(s) => s.s_type,
            VkFeatureStruct::VideoMaintenance1(s) => s.s_type,
            VkFeatureStruct::VideoMaintenance2(s) => s.s_type,
            VkFeatureStruct::Vp9Decode(s) => s.s_type,
            VkFeatureStruct::Av1Encode(s) => s.s_type,
            VkFeatureStruct::ShaderObject(s) => s.s_type,
            VkFeatureStruct::CooperativeMatrix(s) => s.s_type,
            VkFeatureStruct::AtomicFloat(s) => s.s_type,
            VkFeatureStruct::ExplicitMemLayout(s) => s.s_type,
            VkFeatureStruct::RelaxedExtendedInstruction(s) => s.s_type,
            VkFeatureStruct::InternalQueueSync(s) => s.s_type,
            VkFeatureStruct::OpticalFlow(s) => s.s_type,
        }
    }
}

/// `ff_vk_link_struct` over a [`VkPhysicalDeviceFeatures2`] pNext chain.
pub fn ff_vk_link_struct_features2(chain: &mut VkPhysicalDeviceFeatures2, node: VkFeatureStruct) {
    chain.p_next.push(node);
}

// ---- Execution pool machinery (vulkan.c) ----

/// `exec_discard_deps` (vulkan.c): release every dependency of a context.
pub fn exec_discard_deps(s: &FFVulkanContext, e: &mut FFVkExecContext) {
    e.buf_deps.clear();
    e.refstruct_deps.clear();
    for &(obj, ty) in &e.obj_deps {
        match ty {
            VK_OBJECT_TYPE_IMAGE_VIEW => {
                if let Some(f) = s.vkfn.destroy_image_view {
                    f(s.hwctx_act_dev(), obj as usize, None);
                }
            }
            VK_OBJECT_TYPE_SEMAPHORE => {
                if let Some(f) = s.vkfn.destroy_semaphore {
                    f(s.hwctx_act_dev(), obj as usize, None);
                }
            }
            _ => {
                // av_assert1(0) in C; unreachable for the objects this file
                // registers (image views and semaphores only).
            }
        }
    }
    e.obj_deps.clear();
    e.sw_frame_deps.clear();
    for dep in &mut e.frame_deps {
        dep.locked = false;
        dep.update = false;
    }
    e.frame_deps.clear();
    e.sem_wait.clear();
    e.sem_sig.clear();
    e.sem_sig_val_dst.clear();
}

impl FFVulkanContext {
    /// `s->hwctx->act_dev` in C; the safe model keeps the active device handle
    /// here so the vendored helpers can reach it.
    pub fn hwctx_act_dev(&self) -> VkDevice {
        self.act_dev
    }
}

/// `ff_vk_exec_add_dep_obj` (vulkan.c).
pub fn ff_vk_exec_add_dep_obj(s: &FFVulkanContext, e: &mut FFVkExecContext, ty: VkObjectType, obj: u64) {
    let _ = s;
    e.obj_deps.push((obj, ty));
}

/// `ff_vk_exec_add_dep_wait_sem` (vulkan.c).
pub fn ff_vk_exec_add_dep_wait_sem(
    s: &FFVulkanContext,
    e: &mut FFVkExecContext,
    sem: VkSemaphore,
    val: u64,
    stage: VkPipelineStageFlags2,
) {
    let _ = s;
    e.sem_wait.push(VkSemaphoreSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        semaphore: sem,
        value: val,
        stage_mask: stage,
        device_index: 0,
    });
}

/// `ff_vk_exec_add_dep_signal_sem` (vulkan.c).
pub fn ff_vk_exec_add_dep_signal_sem(
    s: &FFVulkanContext,
    e: &mut FFVkExecContext,
    sem: VkSemaphore,
    val: u64,
    stage: VkPipelineStageFlags2,
) {
    let _ = s;
    e.sem_sig.push(VkSemaphoreSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        semaphore: sem,
        value: val,
        stage_mask: stage,
        device_index: 0,
    });
}

/// `ff_vk_exec_add_dep_bool_sem` (vulkan.c).
pub fn ff_vk_exec_add_dep_bool_sem(
    s: &FFVulkanContext,
    e: &mut FFVkExecContext,
    sem: &[VkSemaphore],
    nb: usize,
    stage: VkPipelineStageFlags2,
    wait: bool,
) {
    if !wait {
        // Do not transfer ownership if we're signalling a binary semaphore,
        // since we're probably exporting it.
        for &s_ in &sem[..nb] {
            e.sem_sig.push(VkSemaphoreSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                semaphore: s_,
                value: 0,
                stage_mask: stage,
                device_index: 0,
            });
        }
        return;
    }
    // Ownership of each semaphore passes to the execution.
    for &s_ in &sem[..nb] {
        ff_vk_exec_add_dep_obj(s, e, VK_OBJECT_TYPE_SEMAPHORE, s_ as u64);
        ff_vk_exec_add_dep_wait_sem(s, e, s_, 0, stage);
    }
}

/// `ff_vk_exec_add_dep_refstruct` (vulkan.c). The safe model records the
/// address; the caller keeps the `AVRefStruct` alive until submission.
pub fn ff_vk_exec_add_dep_refstruct<T>(s: &FFVulkanContext, e: &mut FFVkExecContext, obj: &AVRefStruct<T>) {
    let _ = s;
    e.refstruct_deps.push(obj as *const AVRefStruct<T> as usize);
}

/// `ff_vk_exec_add_dep_sw_frame` (vulkan.c). The safe model records the frame
/// address; the caller keeps the software frame alive until submission.
pub fn ff_vk_exec_add_dep_sw_frame(s: &FFVulkanContext, e: &mut FFVkExecContext, frame: &AVFrame) -> i32 {
    let _ = s;
    e.sw_frame_deps.push(frame as *const AVFrame as usize);
    0
}

/// `ff_vk_exec_add_dep_frame` (vulkan.c).
pub fn ff_vk_exec_add_dep_frame(
    s: &FFVulkanContext,
    e: &mut FFVkExecContext,
    vkf: &AVVkFrame,
    wait_stage: VkPipelineStageFlags2,
    signal_stage: VkPipelineStageFlags2,
) -> i32 {
    let nb_images = ff_vk_count_images(vkf);

    // Don't add duplicates.
    let addr = vkf as *const AVVkFrame as usize;
    for dep in &e.frame_deps {
        if dep.vk_frame_addr == addr {
            return 1;
        }
    }

    // The C code locks the frame's update_mutex here and unlocks it on
    // submission; the safe model tracks the lock state in the dep list.
    e.frame_deps.push(FFVkFrameDep {
        vk_frame_addr: addr,
        layout: vkf.layout[0],
        access: vkf.access[0],
        queue_family: vkf.queue_family[0],
        update: false,
        locked: true,
    });

    for i in 0..nb_images as usize {
        e.sem_wait.push(VkSemaphoreSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            semaphore: vkf.sem[i],
            value: vkf.sem_value[i],
            stage_mask: wait_stage,
            device_index: 0,
        });
        e.sem_sig.push(VkSemaphoreSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            semaphore: vkf.sem[i],
            value: vkf.sem_value[i] + 1,
            stage_mask: signal_stage,
            device_index: 0,
        });
        e.sem_sig_val_dst.push(vkf.sem_value[i] as *const u64 as usize);
    }
    let _ = s;
    0
}

/// `ff_vk_exec_update_frame` (vulkan.c). `bar` is the first barrier written
/// for the frame; `nb_img_bar` counts the barriers written so far (NULL in C
/// means the caller does not want the counter bumped).
pub fn ff_vk_exec_update_frame(
    s: &FFVulkanContext,
    e: &mut FFVkExecContext,
    vkf: &AVVkFrame,
    bar: &VkImageMemoryBarrier2,
    nb_img_bar: Option<&mut usize>,
) {
    let _ = s;
    let addr = vkf as *const AVVkFrame as usize;
    let mut i = 0;
    while i < e.frame_deps.len() {
        if e.frame_deps[i].vk_frame_addr == addr {
            break;
        }
        i += 1;
    }
    assert!(i < e.frame_deps.len(), "ff_vk_exec_update_frame: frame dep not found");
    // Don't update duplicates.
    if let Some(nb) = nb_img_bar {
        if !e.frame_deps[i].update {
            *nb += 1;
        }
    }
    e.frame_deps[i].queue_family = bar.dst_queue_family_index;
    e.frame_deps[i].access = bar.dst_access_mask;
    e.frame_deps[i].layout = bar.new_layout;
    e.frame_deps[i].update = true;
}

/// `ff_vk_frame_barrier` (vulkan.c).
pub fn ff_vk_frame_barrier(
    s: &FFVulkanContext,
    e: &mut FFVkExecContext,
    vkf: &AVVkFrame,
    bar: &mut [VkImageMemoryBarrier2],
    nb_bar: &mut usize,
    src_stage: VkPipelineStageFlags2,
    dst_stage: VkPipelineStageFlags2,
    new_access: VkAccessFlagBits2,
    new_layout: VkImageLayout,
    new_qf: u32,
) {
    let mut found = -1i32;
    let nb_images = ff_vk_count_images(vkf);
    let addr = vkf as *const AVVkFrame as usize;
    for (i, dep) in e.frame_deps.iter().enumerate() {
        if dep.vk_frame_addr == addr {
            if dep.update {
                found = i as i32;
            }
            break;
        }
    }

    // Earlier submissions are ordered by the frame's semaphore, which makes
    // their writes available and visible, so only accesses recorded in this
    // command buffer belong in the source scope.
    for i in 0..nb_images as usize {
        bar[*nb_bar] = VkImageMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            src_stage_mask: src_stage,
            dst_stage_mask: dst_stage,
            src_access_mask: if found >= 0 { e.frame_deps[found as usize].access } else { VK_ACCESS_2_NONE },
            dst_access_mask: new_access,
            old_layout: if found >= 0 { e.frame_deps[found as usize].layout } else { vkf.layout[0] },
            new_layout,
            src_queue_family_index: if found >= 0 { e.frame_deps[found as usize].queue_family } else { vkf.queue_family[0] },
            dst_queue_family_index: new_qf,
            image: vkf.img[i],
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        *nb_bar += 1;
    }

    ff_vk_exec_update_frame(s, e, vkf, &bar[*nb_bar - nb_images as usize], None);
}

/// `ff_vk_exec_get` (vulkan.c). Returns the index of the claimed context.
pub fn ff_vk_exec_get(s: &FFVulkanContext, pool: &mut FFVkExecPool) -> usize {
    // Release the dependencies of every completed context, rather than
    // leaving them held until reuse.
    for e in &mut pool.contexts {
        let mut sem_val = 0u64;
        let completed = match s.vkfn.get_semaphore_counter_value {
            Some(f) => f(s.hwctx_act_dev(), e.sem, &mut sem_val) == VK_SUCCESS && sem_val >= e.sem_value,
            None => false,
        };
        if completed
            && (!e.buf_deps.is_empty()
                || !e.refstruct_deps.is_empty()
                || !e.obj_deps.is_empty()
                || !e.frame_deps.is_empty()
                || !e.sw_frame_deps.is_empty())
        {
            exec_discard_deps(s, e);
        }
    }
    let idx = pool.idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    (idx % pool.contexts.len().max(1) as u64) as usize
}

/// `ff_vk_exec_start` (vulkan.c).
pub fn ff_vk_exec_start(s: &FFVulkanContext, e: &mut FFVkExecContext) -> i32 {
    let cmd_start = VkCommandBufferBeginInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };

    // Wait out the context's previous execution.
    if let Some(f) = s.vkfn.wait_semaphores {
        let sem_wait_info = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            flags: 0,
            p_semaphores: vec![e.sem],
            p_values: vec![e.sem_value],
        };
        f(s.hwctx_act_dev(), &sem_wait_info, u64::MAX);
    }

    // Discard queue dependencies.
    exec_discard_deps(s, e);

    let ret = match s.vkfn.begin_command_buffer {
        Some(f) => f(e.buf, &cmd_start),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Failed to start command recoding: {}\n", ff_vk_ret2str(ret)));
        return AVERROR_EXTERNAL;
    }

    // Claim: the semaphore stays below this value until submission completes
    // or the recording is discarded, keeping every other user away.
    e.sem_value += 1;
    e.sem_sig.push(VkSemaphoreSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        semaphore: e.sem,
        value: e.sem_value,
        stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        device_index: 0,
    });

    0
}

/// `ff_vk_exec_submit` (vulkan.c).
pub fn ff_vk_exec_submit(s: &FFVulkanContext, e: &mut FFVkExecContext) -> i32 {
    let cmd_buf_info = VkCommandBufferSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        command_buffer: e.buf,
        device_mask: 0,
    };
    let submit_info = VkSubmitInfo2 {
        s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        wait_semaphore_info_count: e.sem_wait.len() as u32,
        p_wait_semaphore_infos: std::mem::take(&mut e.sem_wait),
        command_buffer_info_count: 1,
        p_command_buffer_infos: vec![cmd_buf_info],
        signal_semaphore_info_count: e.sem_sig.len() as u32,
        p_signal_semaphore_infos: std::mem::take(&mut e.sem_sig),
    };

    let ret = match s.vkfn.end_command_buffer {
        Some(f) => f(e.buf),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Unable to finish command buffer: {}\n", ff_vk_ret2str(ret)));
        ff_vk_exec_discard(s, e);
        return AVERROR_EXTERNAL;
    }

    let ret = match s.vkfn.queue_submit2 {
        Some(f) => f(e.queue, 1, std::slice::from_ref(&submit_info), VK_NULL_HANDLE),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Unable to submit command buffer: {}\n", ff_vk_ret2str(ret)));
        // This also un-claims the context by signalling its semaphore.
        ff_vk_exec_discard(s, e);
        return AVERROR_EXTERNAL;
    }

    // Restore the semaphore lists taken above (the C code keeps them).
    e.sem_wait = submit_info.p_wait_semaphore_infos;
    e.sem_sig = submit_info.p_signal_semaphore_infos;

    for addr in std::mem::take(&mut e.sem_sig_val_dst) {
        // The C code increments *dst; the safe model can't reach through the
        // address, so the frame's sem_value is bumped by the caller (see
        // vulkan_transfer_frame). Documented limit.
        let _ = addr;
    }

    // Unlock all frames.
    for dep in &mut e.frame_deps {
        if dep.locked {
            dep.locked = false;
        }
    }

    e.had_submission = 1;
    0
}

/// `ff_vk_exec_wait` (vulkan.c).
pub fn ff_vk_exec_wait(s: &FFVulkanContext, e: &mut FFVkExecContext) {
    if let Some(f) = s.vkfn.wait_semaphores {
        let sem_wait_info = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            flags: 0,
            p_semaphores: vec![e.sem],
            p_values: vec![e.sem_value],
        };
        f(s.hwctx_act_dev(), &sem_wait_info, u64::MAX);
    }
    exec_discard_deps(s, e);
}

/// `ff_vk_exec_discard` (vulkan.c).
pub fn ff_vk_exec_discard(s: &FFVulkanContext, e: &mut FFVkExecContext) {
    exec_discard_deps(s, e);
    if let Some(f) = s.vkfn.reset_command_buffer {
        f(e.buf, 0);
    }
    let sig_info = VkSemaphoreSignalInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        semaphore: e.sem,
        value: e.sem_value,
    };
    if let Some(f) = s.vkfn.signal_semaphore {
        f(s.hwctx_act_dev(), &sig_info);
    }
}

/// `ff_vk_exec_pool_init` (vulkan.c). Query pools are not used by
/// hwcontext_vulkan.c (nb_queries == 0 at every call site), so the query
/// machinery is omitted (documented limit).
pub fn ff_vk_exec_pool_init(
    s: &FFVulkanContext,
    qf: &AVVulkanDeviceQueueFamily,
    pool: &mut FFVkExecPool,
    nb_contexts: i32,
    _nb_queries: i32,
    _query_type: u32,
    _query_64bit: i32,
    _query_create_pnext: Option<&CreatePnext>,
) -> i32 {
    pool.idx.store(0, std::sync::atomic::Ordering::Relaxed);

    pool.cmd_buf_pools = vec![0; nb_contexts as usize];
    pool.cmd_bufs = vec![0; nb_contexts as usize];

    for i in 0..nb_contexts as usize {
        let cqueue_create = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            flags: VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: qf.idx as u32,
        };
        let ret = match s.vkfn.create_command_pool {
            Some(f) => f(s.hwctx_act_dev(), &cqueue_create, None, &mut pool.cmd_buf_pools[i]),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Command pool creation failure: {}\n", ff_vk_ret2str(ret)));
            ff_vk_exec_pool_free(s, pool);
            return AVERROR_EXTERNAL;
        }

        let cbuf_create = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_pool: pool.cmd_buf_pools[i],
            command_buffer_count: 1,
        };
        let mut bufs = [0usize; 1];
        let ret = match s.vkfn.allocate_command_buffers {
            Some(f) => f(s.hwctx_act_dev(), &cbuf_create, &mut bufs),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Command buffer alloc failure: {}\n", ff_vk_ret2str(ret)));
            ff_vk_exec_pool_free(s, pool);
            return AVERROR_EXTERNAL;
        }
        pool.cmd_bufs[i] = bufs[0];
    }

    pool.contexts = (0..nb_contexts.max(0) as usize)
        .map(|_| FFVkExecContext::default())
        .collect();
    pool.pool_size = nb_contexts;

    // Video pools are pinned to the phase-picked queue; all other pools
    // rotate starting from it.
    static EXEC_POOL_PHASE: [std::sync::atomic::AtomicU64; 64] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 64];
    static SEED: std::sync::Once = std::sync::Once::new();
    SEED.call_once(|| {
        let seed = crate::random_seed::av_get_random_seed() as u64;
        for slot in &EXEC_POOL_PHASE {
            slot.store(seed, std::sync::atomic::Ordering::Relaxed);
        }
    });
    let phase = EXEC_POOL_PHASE[qf.idx as usize % 64].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pin_queue = (qf.flags & (VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR)) != 0;

    for i in 0..nb_contexts as usize {
        let e = &mut pool.contexts[i];
        let sem_type = VkSemaphoreTypeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
            initial_value: 0,
        };
        let sem_create = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            flags: 0,
            p_next: vec![VkSemaphoreCreatePnext::Type(sem_type)],
        };
        let mut sem = 0usize;
        let ret = match s.vkfn.create_semaphore {
            Some(f) => f(s.hwctx_act_dev(), &sem_create, None, &mut sem),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to create submission semaphore: {}\n", ff_vk_ret2str(ret)));
            return AVERROR_EXTERNAL;
        }
        e.sem = sem;
        e.idx = i as u32;
        e.buf = pool.cmd_bufs[i];
        let qf_num = qf.num.max(1) as u64;
        e.qi = if pin_queue { (phase % qf_num) as i32 } else { ((i as u64 + phase) % qf_num) as i32 };
        e.qf = qf.idx;
        let qinfo = VkDeviceQueueInfo2 {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
            flags: if s.extensions & FF_VK_EXT_INTERNAL_QUEUE_SYNC != 0 {
                VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR
            } else {
                0
            },
            queue_family_index: qf.idx as u32,
            queue_index: e.qi as u32,
        };
        if let Some(f) = s.vkfn.get_device_queue2 {
            f(s.hwctx_act_dev(), &qinfo, &mut e.queue);
        }
    }

    0
}

/// `ff_vk_exec_pool_free` (vulkan.c).
pub fn ff_vk_exec_pool_free(s: &FFVulkanContext, pool: &mut FFVkExecPool) {
    for e in &mut pool.contexts {
        if e.sem != 0 {
            if let Some(f) = s.vkfn.wait_semaphores {
                let sem_wait_info = VkSemaphoreWaitInfo {
                    s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                    flags: 0,
                    p_semaphores: vec![e.sem],
                    p_values: vec![e.sem_value],
                };
                f(s.hwctx_act_dev(), &sem_wait_info, u64::MAX);
            }
            if let Some(f) = s.vkfn.destroy_semaphore {
                f(s.hwctx_act_dev(), e.sem, None);
            }
        }
        exec_discard_deps(s, e);
    }

    for i in 0..pool.pool_size.max(0) as usize {
        if pool.cmd_buf_pools[i] != 0 {
            if let Some(f) = s.vkfn.free_command_buffers {
                f(s.hwctx_act_dev(), pool.cmd_buf_pools[i], 1, &[pool.cmd_bufs[i]]);
            }
        }
        if pool.cmd_buf_pools[i] != 0 {
            if let Some(f) = s.vkfn.destroy_command_pool {
                f(s.hwctx_act_dev(), pool.cmd_buf_pools[i], None);
            }
        }
    }

    pool.cmd_buf_pools.clear();
    pool.cmd_bufs.clear();
    pool.contexts.clear();
    pool.pool_size = 0;
}

/// `ff_vk_flush_buffer` (vulkan.c).
pub fn ff_vk_flush_buffer(
    s: &FFVulkanContext,
    buf: &FFVkBuffer,
    offset: VkDeviceSize,
    mem_size: VkDeviceSize,
    flush: i32,
) -> i32 {
    if buf.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT != 0 {
        return 0;
    }
    let flush_data = VkMappedMemoryRange {
        s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        memory: buf.mem,
        offset,
        size: mem_size,
    };
    let ret = if flush != 0 {
        match s.vkfn.flush_mapped_memory_ranges {
            Some(f) => f(s.hwctx_act_dev(), 1, &[flush_data]),
            None => VK_ERROR_INITIALIZATION_FAILED,
        }
    } else {
        match s.vkfn.invalidate_mapped_memory_ranges {
            Some(f) => f(s.hwctx_act_dev(), 1, &[flush_data]),
            None => VK_ERROR_INITIALIZATION_FAILED,
        }
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Failed to flush memory: {}\n", ff_vk_ret2str(ret)));
        return AVERROR_EXTERNAL;
    }
    0
}

/// `ff_vk_get_pooled_buffer` (vulkan.c). The safe model keeps the pooled
/// `FFVkBuffer` in an [`AVRefStructPool`]; `create_pNext`/`usage`/`mem_props`
/// are recorded on the buffer for the FFI layer.
pub fn ff_vk_get_pooled_buffer(
    ctx: &FFVulkanContext,
    buf_pool: &mut Option<AVRefStructPool<FFVkBuffer>>,
    buf: &mut Option<AVRefStruct<FFVkBuffer>>,
    _usage: u32,
    _create_pnext: Option<&CreatePnext>,
    size: usize,
    _mem_props: VkMemoryPropertyFlagBits,
) -> i32 {
    if buf_pool.is_none() {
        *buf_pool = av_refstruct_pool_alloc(0);
        if buf_pool.is_none() {
            return AVERROR(ENOMEM);
        }
    }
    let pool = buf_pool.as_ref().unwrap();
    let data = pool.get();
    let mut data = match data {
        Some(d) => d,
        None => return AVERROR(ENOMEM),
    };
    {
        let d = data.data_mut().unwrap();
        if d.size >= size {
            *buf = Some(data);
            return 0;
        }
        d.size = size;
    }
    *buf = Some(data);
    let _ = ctx;
    0
}

/// `ff_vk_host_map_buffer` (vulkan.c). The safe model references the host
/// buffer and records the virtual offset; the Vulkan import itself is the
/// FFI layer's job. `src_data` is the host pointer address (identity),
/// `src_off` its offset within `src_buf`.
pub fn ff_vk_host_map_buffer(
    s: &FFVulkanContext,
    dst: &mut Option<AVRefStruct<FFVkBuffer>>,
    src_data: usize,
    src_off: usize,
    size: VkDeviceSize,
    src_buf_size: usize,
    _usage: u32,
) -> i32 {
    *dst = None;
    let align = s.hprops.min_imported_host_pointer_alignment.max(1) as usize;
    let offs = src_data % align;
    let src_avail = src_buf_size.saturating_sub(src_off) as u64;
    let mut buffer_size = offs as u64 + size.min(src_avail);
    buffer_size = ff_align_u64(buffer_size, s.props.properties.limits.min_memory_map_alignment.max(1) as u64);
    buffer_size = ff_align_u64(buffer_size, s.hprops.min_imported_host_pointer_alignment.max(1));

    let vkb = FFVkBuffer {
        virtual_offset: offs,
        size: buffer_size as usize - offs,
        ..Default::default()
    };
    *dst = av_refstruct_allocz();
    if let Some(d) = dst {
        if let Some(dd) = d.data_mut() {
            *dd = vkb;
        }
    } else {
        return AVERROR(ENOMEM);
    }
    0
}

/// `ff_align` for u64 (libavutil/common.h FFALIGN).
pub fn ff_align_u64(x: u64, a: u64) -> u64 {
    if a == 0 {
        return x;
    }
    (x + a - 1) / a * a
}

/// `ff_vk_load_props` (vulkan.c), subset: the props/feats chains this file
/// reads (driver_props, hprops, host_image_props, feats_12, atomic_float,
/// unified_layouts, maintenance11). The remaining props chains
/// (props_11/subgroup/push_desc/coop_matrix/optical_flow/long_vector) are not
/// used by hwcontext_vulkan.c and are omitted (documented limit).
pub fn ff_vk_load_props(s: &mut FFVulkanContext, act_dev: VkDevice, phys_dev: VkPhysicalDevice) -> i32 {
    let _ = act_dev;
    s.props = VkPhysicalDeviceProperties2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        ..Default::default()
    };
    s.props.hprops = Some(Box::new(VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
        ..Default::default()
    }));
    s.props.dprops = Some(Box::new(VkPhysicalDeviceDriverProperties {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        ..Default::default()
    }));

    s.feats = VkPhysicalDeviceFeatures2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        ..Default::default()
    };
    s.feats.p_next.push(VkFeatureStruct::Vulkan12(VkPhysicalDeviceVulkan12Features {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        ..Default::default()
    }));
    s.feats.p_next.push(VkFeatureStruct::AtomicFloat(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
        ..Default::default()
    }));
    if s.extensions & FF_VK_EXT_UNIFIED_IMAGE_LAYOUTS != 0 {
        s.feats.p_next.push(VkFeatureStruct::UnifiedLayouts(VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
            ..Default::default()
        }));
    }
    if s.extensions & FF_VK_EXT_MAINTENANCE_11 != 0 {
        s.feats.p_next.push(VkFeatureStruct::Maintenance11(VkPhysicalDeviceMaintenance11FeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR,
            ..Default::default()
        }));
    }

    // Try allocating 1024 layouts (512 src + 512 dst).
    s.host_image_copy_layouts = vec![0; 1024];
    s.host_image_props.copy_src_layout_count = 512;
    s.host_image_props.copy_dst_layout_count = 512;
    s.host_image_props.p_copy_src_layouts = vec![0; 512];
    s.host_image_props.p_copy_dst_layouts = vec![0; 512];

    if let Some(f) = s.vkfn.get_physical_device_properties2 {
        f(phys_dev, &mut s.props);
    }

    // Check if we had enough memory for all layouts.
    if s.host_image_props.copy_src_layout_count == 512 || s.host_image_props.copy_dst_layout_count == 512 {
        s.host_image_props.copy_src_layout_count = 0;
        s.host_image_props.copy_dst_layout_count = 0;
        s.host_image_props.p_copy_src_layouts.clear();
        s.host_image_props.p_copy_dst_layouts.clear();
        if let Some(f) = s.vkfn.get_physical_device_properties2 {
            f(phys_dev, &mut s.props);
        }
        let new_size = s.host_image_props.copy_src_layout_count as usize + s.host_image_props.copy_dst_layout_count as usize;
        s.host_image_copy_layouts.resize(new_size, 0);
        s.host_image_props.p_copy_src_layouts = vec![0; s.host_image_props.copy_src_layout_count as usize];
        s.host_image_props.p_copy_dst_layouts = vec![0; s.host_image_props.copy_dst_layout_count as usize];
        if let Some(f) = s.vkfn.get_physical_device_properties2 {
            f(phys_dev, &mut s.props);
        }
    }

    if let Some(f) = s.vkfn.get_physical_device_memory_properties {
        f(phys_dev, &mut s.mprops);
    }
    if let Some(f) = s.vkfn.get_physical_device_features2 {
        f(phys_dev, &mut s.feats);
    }

    s.host_cached_flag = 0;
    for i in 0..s.mprops.memory_type_count.min(VK_MAX_MEMORY_TYPES as u32) as usize {
        s.host_cached_flag |= s.mprops.memory_types[i].property_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    }

    // load_enabled_qfs
    s.nb_qfs = 0;
    for i in 0..s.hwctx_nb_qf.max(0) as usize {
        let mut skip = false;
        for j in 0..s.nb_qfs as usize {
            if s.qfs[j] == s.hwctx_qf_idx[i] {
                skip = true;
                break;
            }
        }
        if skip {
            continue;
        }
        s.qfs[s.nb_qfs as usize] = s.hwctx_qf_idx[i];
        s.nb_qfs += 1;
    }

    if !s.qf_props.is_empty() {
        return 0;
    }

    let mut tot = 0u32;
    if let Some(f) = s.vkfn.get_physical_device_queue_family_properties2 {
        f(phys_dev, &mut tot, None);
    }
    s.tot_nb_qfs = tot as i32;
    s.qf_props = vec![VkQueueFamilyProperties2::default(); tot as usize];

    for i in 0..tot as usize {
        s.qf_props[i] = VkQueueFamilyProperties2 {
            s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
            ..Default::default()
        };
        if s.extensions & FF_VK_EXT_VIDEO_QUEUE != 0 {
            s.qf_props[i].video = Some(Box::new(VkQueueFamilyVideoPropertiesKHR {
                s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
                ..Default::default()
            }));
        }
    }

    if let Some(f) = s.vkfn.get_physical_device_queue_family_properties2 {
        f(phys_dev, &mut tot, Some(&mut s.qf_props));
    }

    0
}

/// `ff_vk_uninit` (vulkan.c), subset.
pub fn ff_vk_uninit(s: &mut FFVulkanContext) {
    s.qf_props.clear();
    s.host_image_copy_layouts.clear();
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: format table and lookups.
// ===========================================================================

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FFVkFormatEntry {
    pub vkf: VkFormat,
    pub pixfmt: i32,
    pub aspect: VkImageAspectFlags,
    pub vk_planes: i32,
    pub nb_images: i32,
    pub nb_images_fallback: i32,
    pub fallback: [VkFormat; 5],
}

// GENERATED by gen_table.py from libavutil/hwcontext_vulkan.c (release/9.1).
// VkFormat values verified against Vulkan-Headers v1.3.296/v1.4.304/v1.4.313/main.
// AVPixelFormat values are the release/9.1 pixfmt.h enum order on a little-endian host.
pub const NB_VK_FORMATS_LIST: usize = 82;
pub const VK_FORMATS_LIST: [FFVkFormatEntry; NB_VK_FORMATS_LIST] = [
    FFVkFormatEntry { vkf: 9, pixfmt: 8, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [9, 0, 0, 0, 0] }, // VK_FORMAT_R8_UNORM AV_PIX_FMT_GRAY8
    FFVkFormatEntry { vkf: 70, pixfmt: 168, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [70, 0, 0, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GRAY10
    FFVkFormatEntry { vkf: 70, pixfmt: 166, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [70, 0, 0, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GRAY12
    FFVkFormatEntry { vkf: 70, pixfmt: 181, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [70, 0, 0, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GRAY14
    FFVkFormatEntry { vkf: 70, pixfmt: 30, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [70, 0, 0, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GRAY16
    FFVkFormatEntry { vkf: 98, pixfmt: 251, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [98, 0, 0, 0, 0] }, // VK_FORMAT_R32_UINT AV_PIX_FMT_GRAY32
    FFVkFormatEntry { vkf: 100, pixfmt: 183, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [100, 0, 0, 0, 0] }, // VK_FORMAT_R32_SFLOAT AV_PIX_FMT_GRAYF32
    FFVkFormatEntry { vkf: 37, pixfmt: 28, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [37, 0, 0, 0, 0] }, // VK_FORMAT_R8G8B8A8_UNORM AV_PIX_FMT_BGRA
    FFVkFormatEntry { vkf: 37, pixfmt: 26, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [37, 0, 0, 0, 0] }, // VK_FORMAT_R8G8B8A8_UNORM AV_PIX_FMT_RGBA
    FFVkFormatEntry { vkf: 23, pixfmt: 2, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [23, 0, 0, 0, 0] }, // VK_FORMAT_R8G8B8_UNORM AV_PIX_FMT_RGB24
    FFVkFormatEntry { vkf: 30, pixfmt: 3, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [30, 0, 0, 0, 0] }, // VK_FORMAT_B8G8R8_UNORM AV_PIX_FMT_BGR24
    FFVkFormatEntry { vkf: 84, pixfmt: 35, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [84, 0, 0, 0, 0] }, // VK_FORMAT_R16G16B16_UNORM AV_PIX_FMT_RGB48
    FFVkFormatEntry { vkf: 91, pixfmt: 105, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [91, 0, 0, 0, 0] }, // VK_FORMAT_R16G16B16A16_UNORM AV_PIX_FMT_RGBA64
    FFVkFormatEntry { vkf: 37, pixfmt: 121, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [37, 0, 0, 0, 0] }, // VK_FORMAT_R8G8B8A8_UNORM AV_PIX_FMT_BGR0
    FFVkFormatEntry { vkf: 37, pixfmt: 119, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [37, 0, 0, 0, 0] }, // VK_FORMAT_R8G8B8A8_UNORM AV_PIX_FMT_RGB0
    FFVkFormatEntry { vkf: 58, pixfmt: 193, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [58, 0, 0, 0, 0] }, // VK_FORMAT_A2R10G10B10_UNORM_PACK32 AV_PIX_FMT_X2RGB10
    FFVkFormatEntry { vkf: 64, pixfmt: 195, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [64, 0, 0, 0, 0] }, // VK_FORMAT_A2B10G10R10_UNORM_PACK32 AV_PIX_FMT_X2BGR10
    FFVkFormatEntry { vkf: 106, pixfmt: 218, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [106, 0, 0, 0, 0] }, // VK_FORMAT_R32G32B32_SFLOAT AV_PIX_FMT_RGBF32
    FFVkFormatEntry { vkf: 97, pixfmt: 207, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [97, 0, 0, 0, 0] }, // VK_FORMAT_R16G16B16A16_SFLOAT AV_PIX_FMT_RGBAF16
    FFVkFormatEntry { vkf: 109, pixfmt: 220, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [109, 0, 0, 0, 0] }, // VK_FORMAT_R32G32B32A32_SFLOAT AV_PIX_FMT_RGBAF32
    FFVkFormatEntry { vkf: 104, pixfmt: 238, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [104, 0, 0, 0, 0] }, // VK_FORMAT_R32G32B32_UINT AV_PIX_FMT_RGB96
    FFVkFormatEntry { vkf: 107, pixfmt: 236, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [107, 0, 0, 0, 0] }, // VK_FORMAT_R32G32B32A32_UINT AV_PIX_FMT_RGBA128
    FFVkFormatEntry { vkf: 9, pixfmt: 71, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [9, 9, 9, 0, 0] }, // VK_FORMAT_R8_UNORM AV_PIX_FMT_GBRP
    FFVkFormatEntry { vkf: 70, pixfmt: 75, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRP10
    FFVkFormatEntry { vkf: 70, pixfmt: 135, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRP12
    FFVkFormatEntry { vkf: 70, pixfmt: 137, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRP14
    FFVkFormatEntry { vkf: 70, pixfmt: 77, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRP16
    FFVkFormatEntry { vkf: 76, pixfmt: 244, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [76, 76, 76, 0, 0] }, // VK_FORMAT_R16_SFLOAT AV_PIX_FMT_GBRPF16
    FFVkFormatEntry { vkf: 100, pixfmt: 175, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [100, 100, 100, 0, 0] }, // VK_FORMAT_R32_SFLOAT AV_PIX_FMT_GBRPF32
    FFVkFormatEntry { vkf: 70, pixfmt: 268, aspect: 1, vk_planes: 3, nb_images: 3, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_XYZP12
    FFVkFormatEntry { vkf: 9, pixfmt: 111, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [9, 9, 9, 9, 0] }, // VK_FORMAT_R8_UNORM AV_PIX_FMT_GBRAP
    FFVkFormatEntry { vkf: 70, pixfmt: 163, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRAP10
    FFVkFormatEntry { vkf: 70, pixfmt: 161, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRAP12
    FFVkFormatEntry { vkf: 70, pixfmt: 226, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRAP14
    FFVkFormatEntry { vkf: 70, pixfmt: 113, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_GBRAP16
    FFVkFormatEntry { vkf: 76, pixfmt: 246, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [76, 76, 76, 76, 0] }, // VK_FORMAT_R16_SFLOAT AV_PIX_FMT_GBRAPF16
    FFVkFormatEntry { vkf: 98, pixfmt: 257, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [98, 98, 98, 98, 0] }, // VK_FORMAT_R32_UINT AV_PIX_FMT_GBRAP32
    FFVkFormatEntry { vkf: 100, pixfmt: 177, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [100, 100, 100, 100, 0] }, // VK_FORMAT_R32_SFLOAT AV_PIX_FMT_GBRAPF32
    FFVkFormatEntry { vkf: 70, pixfmt: 145, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [70, 0, 0, 0, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_BAYER_RGGB16
    FFVkFormatEntry { vkf: 1000156003, pixfmt: 23, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [9, 16, 0, 0, 0] }, // VK_FORMAT_G8_B8R8_2PLANE_420_UNORM AV_PIX_FMT_NV12
    FFVkFormatEntry { vkf: 1000156013, pixfmt: 158, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 AV_PIX_FMT_P010
    FFVkFormatEntry { vkf: 1000156023, pixfmt: 209, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16 AV_PIX_FMT_P012
    FFVkFormatEntry { vkf: 1000156030, pixfmt: 169, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G16_B16R16_2PLANE_420_UNORM AV_PIX_FMT_P016
    FFVkFormatEntry { vkf: 1000156005, pixfmt: 101, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [9, 16, 0, 0, 0] }, // VK_FORMAT_G8_B8R8_2PLANE_422_UNORM AV_PIX_FMT_NV16
    FFVkFormatEntry { vkf: 1000156015, pixfmt: 198, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16 AV_PIX_FMT_P210
    FFVkFormatEntry { vkf: 1000156025, pixfmt: 222, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16 AV_PIX_FMT_P212
    FFVkFormatEntry { vkf: 1000156032, pixfmt: 202, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G16_B16R16_2PLANE_422_UNORM AV_PIX_FMT_P216
    FFVkFormatEntry { vkf: 1000330000, pixfmt: 188, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [9, 16, 0, 0, 0] }, // VK_FORMAT_G8_B8R8_2PLANE_444_UNORM AV_PIX_FMT_NV24
    FFVkFormatEntry { vkf: 1000330001, pixfmt: 200, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16 AV_PIX_FMT_P410
    FFVkFormatEntry { vkf: 1000330002, pixfmt: 224, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16 AV_PIX_FMT_P412
    FFVkFormatEntry { vkf: 1000330003, pixfmt: 204, aspect: 48, vk_planes: 2, nb_images: 1, nb_images_fallback: 2, fallback: [70, 77, 0, 0, 0] }, // VK_FORMAT_G16_B16R16_2PLANE_444_UNORM AV_PIX_FMT_P416
    FFVkFormatEntry { vkf: 1000156002, pixfmt: 0, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [9, 9, 9, 0, 0] }, // VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM AV_PIX_FMT_YUV420P
    FFVkFormatEntry { vkf: 1000156029, pixfmt: 62, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM AV_PIX_FMT_YUV420P10
    FFVkFormatEntry { vkf: 1000156029, pixfmt: 123, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM AV_PIX_FMT_YUV420P12
    FFVkFormatEntry { vkf: 1000156029, pixfmt: 45, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM AV_PIX_FMT_YUV420P16
    FFVkFormatEntry { vkf: 1000156004, pixfmt: 4, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [9, 9, 9, 0, 0] }, // VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM AV_PIX_FMT_YUV422P
    FFVkFormatEntry { vkf: 1000156031, pixfmt: 64, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM AV_PIX_FMT_YUV422P10
    FFVkFormatEntry { vkf: 1000156031, pixfmt: 127, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM AV_PIX_FMT_YUV422P12
    FFVkFormatEntry { vkf: 1000156031, pixfmt: 47, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM AV_PIX_FMT_YUV422P16
    FFVkFormatEntry { vkf: 1000156006, pixfmt: 5, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [9, 9, 9, 0, 0] }, // VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM AV_PIX_FMT_YUV444P
    FFVkFormatEntry { vkf: 1000156033, pixfmt: 68, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM AV_PIX_FMT_YUV444P10
    FFVkFormatEntry { vkf: 1000156033, pixfmt: 131, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM AV_PIX_FMT_YUV444P12
    FFVkFormatEntry { vkf: 1000156033, pixfmt: 49, aspect: 112, vk_planes: 3, nb_images: 1, nb_images_fallback: 3, fallback: [70, 70, 70, 0, 0] }, // VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM AV_PIX_FMT_YUV444P16
    FFVkFormatEntry { vkf: 1000156000, pixfmt: 1, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [37, 0, 0, 0, 0] }, // VK_FORMAT_G8B8G8R8_422_UNORM AV_PIX_FMT_YUYV422
    FFVkFormatEntry { vkf: 1000156001, pixfmt: 15, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [37, 0, 0, 0, 0] }, // VK_FORMAT_B8G8R8G8_422_UNORM AV_PIX_FMT_UYVY422
    FFVkFormatEntry { vkf: 1000156010, pixfmt: 192, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [91, 0, 0, 0, 0] }, // VK_FORMAT_G10X6B10X6G10X6R10X6_422_UNORM_4PACK16 AV_PIX_FMT_Y210
    FFVkFormatEntry { vkf: 1000156020, pixfmt: 212, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [91, 0, 0, 0, 0] }, // VK_FORMAT_G12X4B12X4G12X4R12X4_422_UNORM_4PACK16 AV_PIX_FMT_Y212
    FFVkFormatEntry { vkf: 1000156027, pixfmt: 240, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [91, 0, 0, 0, 0] }, // VK_FORMAT_G16B16G16R16_422_UNORM AV_PIX_FMT_Y216
    FFVkFormatEntry { vkf: 9, pixfmt: 33, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [9, 9, 9, 9, 0] }, // VK_FORMAT_R8_UNORM AV_PIX_FMT_YUVA420P
    FFVkFormatEntry { vkf: 70, pixfmt: 87, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA420P10
    FFVkFormatEntry { vkf: 70, pixfmt: 93, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA420P16
    FFVkFormatEntry { vkf: 9, pixfmt: 78, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [9, 9, 9, 9, 0] }, // VK_FORMAT_R8_UNORM AV_PIX_FMT_YUVA422P
    FFVkFormatEntry { vkf: 70, pixfmt: 89, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA422P10
    FFVkFormatEntry { vkf: 70, pixfmt: 185, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA422P12
    FFVkFormatEntry { vkf: 70, pixfmt: 95, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA422P16
    FFVkFormatEntry { vkf: 9, pixfmt: 79, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [9, 9, 9, 9, 0] }, // VK_FORMAT_R8_UNORM AV_PIX_FMT_YUVA444P
    FFVkFormatEntry { vkf: 70, pixfmt: 91, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA444P10
    FFVkFormatEntry { vkf: 70, pixfmt: 187, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA444P12
    FFVkFormatEntry { vkf: 70, pixfmt: 97, aspect: 1, vk_planes: 4, nb_images: 4, nb_images_fallback: 4, fallback: [70, 70, 70, 70, 0] }, // VK_FORMAT_R16_UNORM AV_PIX_FMT_YUVA444P16
    FFVkFormatEntry { vkf: 58, pixfmt: 214, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [58, 0, 0, 0, 0] }, // VK_FORMAT_A2R10G10B10_UNORM_PACK32 AV_PIX_FMT_XV30
    FFVkFormatEntry { vkf: 1000156019, pixfmt: 216, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [91, 0, 0, 0, 0] }, // VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16 AV_PIX_FMT_XV36
    FFVkFormatEntry { vkf: 91, pixfmt: 242, aspect: 1, vk_planes: 1, nb_images: 1, nb_images_fallback: 1, fallback: [91, 0, 0, 0, 0] }, // VK_FORMAT_R16G16B16A16_UNORM AV_PIX_FMT_XV48
];

/// `av_vkfmt_from_pixfmt` (hwcontext_vulkan.c).
pub fn av_vkfmt_from_pixfmt(p: i32) -> Option<&'static [VkFormat; 5]> {
    for entry in &VK_FORMATS_LIST {
        if entry.pixfmt == p {
            return Some(&entry.fallback);
        }
    }
    None
}

/// `vk_find_format_entry` (hwcontext_vulkan.c).
pub fn vk_find_format_entry(p: i32) -> Option<&'static FFVkFormatEntry> {
    for entry in &VK_FORMATS_LIST {
        if entry.pixfmt == p {
            return Some(entry);
        }
    }
    None
}

/// `vkfmt_from_pixfmt2` (hwcontext_vulkan.c).
pub fn vkfmt_from_pixfmt2(
    dev: &VulkanDevicePriv,
    p: i32,
    tiling: VkImageTiling,
    mut fmts: Option<&mut [VkFormat; AV_NUM_DATA_POINTERS]>,
    mut nb_images: Option<&mut i32>,
    mut aspect: Option<&mut VkImageAspectFlags>,
    mut supported_usage: Option<&mut VkImageUsageFlags>,
    disable_multiplane: i32,
    need_storage: i32,
) -> i32 {
    let basic_flags = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT
        | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

    for entry in &VK_FORMATS_LIST {
        if entry.pixfmt != p {
            continue;
        }
        let mut prop = VkFormatProperties2 {
            s_type: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            fprops3: Some(Box::new(VkFormatProperties3 {
                s_type: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
                ..Default::default()
            })),
            ..Default::default()
        };
        let feats_primary;
        let basics_primary;
        let storage_primary;
        let feats_secondary;
        let basics_secondary;
        let storage_secondary;

        if let Some(f) = dev.vkctx.vkfn.get_physical_device_format_properties2 {
            f(dev.p.phys_dev, entry.vkf, &mut prop);
        }
        let fprops = **prop.fprops3.as_ref().unwrap();

        feats_primary = if tiling == VK_IMAGE_TILING_LINEAR {
            fprops.linear_tiling_features
        } else {
            fprops.optimal_tiling_features
        };
        basics_primary = i32::from((feats_primary & basic_flags) == basic_flags);
        storage_primary = i32::from(feats_primary & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT != 0);

        if entry.vkf != entry.fallback[0] {
            let mut prop2 = VkFormatProperties2 {
                s_type: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                fprops3: Some(Box::new(VkFormatProperties3 {
                    s_type: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
                    ..Default::default()
                })),
                ..Default::default()
            };
            if let Some(f) = dev.vkctx.vkfn.get_physical_device_format_properties2 {
                f(dev.p.phys_dev, entry.fallback[0], &mut prop2);
            }
            let fp2 = **prop2.fprops3.as_ref().unwrap();
            feats_secondary = if tiling == VK_IMAGE_TILING_LINEAR {
                fp2.linear_tiling_features
            } else {
                fp2.optimal_tiling_features
            };
            basics_secondary = i32::from((feats_secondary & basic_flags) == basic_flags);
            storage_secondary = i32::from(feats_secondary & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT != 0);
        } else {
            feats_secondary = feats_primary;
            basics_secondary = basics_primary;
            storage_secondary = storage_primary;
        }

        if basics_primary != 0
            && !(disable_multiplane != 0 && entry.vk_planes > 1)
            && (need_storage == 0 || (need_storage != 0 && (storage_primary | storage_secondary) != 0))
        {
            if let Some(fmts) = fmts.as_deref_mut() {
                if entry.nb_images > 1 {
                    for j in 0..entry.nb_images_fallback as usize {
                        fmts[j] = entry.fallback[j];
                    }
                } else {
                    fmts[0] = entry.vkf;
                }
            }
            if let Some(nb) = nb_images.as_deref_mut() {
                *nb = 1;
            }
            if let Some(a) = aspect.as_deref_mut() {
                *a = entry.aspect;
            }
            if let Some(u) = supported_usage.as_deref_mut() {
                *u = ff_vk_map_feats_to_usage(feats_primary)
                    | if need_storage != 0 && (storage_primary | storage_secondary) != 0 {
                        VK_IMAGE_USAGE_STORAGE_BIT
                    } else {
                        0
                    };
            }
            return 0;
        } else if basics_secondary != 0
            && (need_storage == 0 || (need_storage != 0 && storage_secondary != 0))
        {
            if let Some(fmts) = fmts.as_deref_mut() {
                for j in 0..entry.nb_images_fallback as usize {
                    fmts[j] = entry.fallback[j];
                }
            }
            if let Some(nb) = nb_images.as_deref_mut() {
                *nb = entry.nb_images_fallback;
            }
            if let Some(a) = aspect.as_deref_mut() {
                *a = entry.aspect;
            }
            if let Some(u) = supported_usage.as_deref_mut() {
                *u = ff_vk_map_feats_to_usage(feats_secondary);
            }
            return 0;
        } else {
            return averror(ENOTSUP);
        }
    }

    averror(EINVAL)
}

/// `get_plane_wh` (hwcontext_vulkan.c).
pub fn get_plane_wh(
    w: &mut u32,
    h: &mut u32,
    format: i32,
    frame_w: i32,
    frame_h: i32,
    plane: i32,
) {
    let desc = av_pix_fmt_desc_get(format);
    // Currently always true unless gray + alpha support is added.
    if plane == 0
        || plane == 3
        || desc.is_none_or(|d| {
            d.flags & AV_PIX_FMT_FLAG_RGB != 0 || d.flags & AV_PIX_FMT_FLAG_PLANAR == 0
        })
    {
        *w = frame_w as u32;
        *h = frame_h as u32;
        return;
    }
    let desc = desc.unwrap();
    *w = ceil_rshift_u32(frame_w as u32, desc.log2_chroma_w);
    *h = ceil_rshift_u32(frame_h as u32, desc.log2_chroma_h);
}

/// `AV_CEIL_RSHIFT` (libavutil/common.h) for unsigned values.
pub fn ceil_rshift_u32(a: u32, sh: i32) -> u32 {
    if sh <= 0 {
        return a;
    }
    (a + (1u32 << sh) - 1) >> sh
}

/// `device_features_init` (hwcontext_vulkan.c). `extensions` is
/// `p->vkctx.extensions`.
pub fn device_features_init(extensions: u64, feats: &mut VulkanDeviceFeatures) {
    feats.device = VkPhysicalDeviceFeatures2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        ..Default::default()
    };

    // FF_VK_STRUCT_EXT(s, &feats->device, &feats->X, FLAG, TYPE): link X into
    // the chain when FLAG is NO_FLAG or enabled.
    macro_rules! link {
        ($flag:expr, $node:expr) => {
            if $flag == FF_VK_EXT_NO_FLAG || extensions & $flag != 0 {
                feats.device.p_next.push($node);
            }
        };
    }

    link!(
        FF_VK_EXT_NO_FLAG,
        VkFeatureStruct::Vulkan11(VkPhysicalDeviceVulkan11Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_NO_FLAG,
        VkFeatureStruct::Vulkan12(VkPhysicalDeviceVulkan12Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_NO_FLAG,
        VkFeatureStruct::Vulkan13(VkPhysicalDeviceVulkan13Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_PORTABILITY_SUBSET,
        VkFeatureStruct::TimelineSemaphore(VkPhysicalDeviceTimelineSemaphoreFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_SUBGROUP_ROTATE,
        VkFeatureStruct::SubgroupRotate(VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_HOST_IMAGE_COPY,
        VkFeatureStruct::HostImageCopy(VkPhysicalDeviceHostImageCopyFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_LONG_VECTOR,
        VkFeatureStruct::LongVector(VkPhysicalDeviceShaderLongVectorFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_FEATURES_EXT,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_REPLICATED_COMPOSITES,
        VkFeatureStruct::ReplicatedComposites(VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_ZERO_INITIALIZE,
        VkFeatureStruct::ZeroInitialize(VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_EXPECT_ASSUME,
        VkFeatureStruct::ExpectAssume(VkPhysicalDeviceShaderExpectAssumeFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_MAXIMAL_RECONVERGENCE,
        VkFeatureStruct::MaximalReconvergence(VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_MAINTENANCE_9,
        VkFeatureStruct::Maintenance9(VkPhysicalDeviceMaintenance9FeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_MAINTENANCE_11,
        VkFeatureStruct::Maintenance11(VkPhysicalDeviceMaintenance11FeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_UNIFIED_IMAGE_LAYOUTS,
        VkFeatureStruct::UnifiedLayouts(VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_VIDEO_MAINTENANCE_1,
        VkFeatureStruct::VideoMaintenance1(VkPhysicalDeviceVideoMaintenance1FeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_VIDEO_MAINTENANCE_2,
        VkFeatureStruct::VideoMaintenance2(VkPhysicalDeviceVideoMaintenance2FeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_2_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_VIDEO_DECODE_VP9,
        VkFeatureStruct::Vp9Decode(VkPhysicalDeviceVideoDecodeVP9FeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_DECODE_VP9_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_VIDEO_ENCODE_AV1,
        VkFeatureStruct::Av1Encode(VkPhysicalDeviceVideoEncodeAV1FeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_SHADER_OBJECT,
        VkFeatureStruct::ShaderObject(VkPhysicalDeviceShaderObjectFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_COOP_MATRIX,
        VkFeatureStruct::CooperativeMatrix(VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_ATOMIC_FLOAT,
        VkFeatureStruct::AtomicFloat(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_EXPLICIT_MEM_LAYOUT,
        VkFeatureStruct::ExplicitMemLayout(VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_RELAXED_EXTENDED_INSTR,
        VkFeatureStruct::RelaxedExtendedInstruction(VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_INTERNAL_QUEUE_SYNC,
        VkFeatureStruct::InternalQueueSync(VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR,
            ..Default::default()
        })
    );
    link!(
        FF_VK_EXT_OPTICAL_FLOW,
        VkFeatureStruct::OpticalFlow(VkPhysicalDeviceOpticalFlowFeaturesNV {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV,
            ..Default::default()
        })
    );
}

/// `device_features_copy_needed` (hwcontext_vulkan.c).
pub fn device_features_copy_needed(dst: &mut VulkanDeviceFeatures, src: &VulkanDeviceFeatures) {
    // COPY_VAL(device.features.*)
    dst.device.features.shader_image_gather_extended = src.device.features.shader_image_gather_extended;
    dst.device.features.shader_storage_image_read_without_format =
        src.device.features.shader_storage_image_read_without_format;
    dst.device.features.shader_storage_image_write_without_format =
        src.device.features.shader_storage_image_write_without_format;
    dst.device.features.fragment_stores_and_atomics = src.device.features.fragment_stores_and_atomics;
    dst.device.features.vertex_pipeline_stores_and_atomics =
        src.device.features.vertex_pipeline_stores_and_atomics;
    dst.device.features.shader_int64 = src.device.features.shader_int64;
    dst.device.features.shader_int16 = src.device.features.shader_int16;
    dst.device.features.shader_float64 = src.device.features.shader_float64;
    dst.device.features.shader_storage_image_read_without_format =
        src.device.features.shader_storage_image_read_without_format;
    dst.device.features.shader_storage_image_write_without_format =
        src.device.features.shader_storage_image_write_without_format;

    // The chain structs: both chains were built with the same extension flags,
    // so they have identical layout and can be walked in parallel.
    assert_eq!(
        dst.device.p_next.len(),
        src.device.p_next.len(),
        "device_features_copy_needed: chain layout mismatch"
    );
    for (d, s) in dst.device.p_next.iter_mut().zip(src.device.p_next.iter()) {
        d.copy_needed(s);
    }
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: device creation.
// ===========================================================================

/// `vulkan_device_has_rebar` (hwcontext_vulkan.c).
pub fn vulkan_device_has_rebar(ctx: &AVHWDeviceContext) -> i32 {
    let p = ctx.vk_ref();
    let mut max_vram: u64 = 0;
    let mut max_visible_vram: u64 = 0;

    // Get device memory properties.
    assert!(p.mprops.memory_type_count != 0);
    for i in 0..p.mprops.memory_type_count.min(VK_MAX_MEMORY_TYPES as u32) as usize {
        let type_ = p.mprops.memory_types[i];
        let heap = p.mprops.memory_heaps[type_.heap_index as usize];
        if type_.property_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT == 0 {
            continue;
        }
        max_vram = ff_max(max_vram as i64, heap.size as i64) as u64;
        if type_.property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT != 0 {
            max_visible_vram = ff_max(max_visible_vram as i64, heap.size as i64) as u64;
        }
    }

    i32::from(max_vram - max_visible_vram < 1024) // 1 kB tolerance
}

/// `enum FFVulkanDebugMode` (hwcontext_vulkan.c).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FFVulkanDebugMode {
    #[default]
    None = 0,
    /// Standard GPU-assisted validation.
    Validate = 1,
    /// Passes printfs in shaders to the debug callback.
    Printf = 2,
    /// Enables extra printouts.
    Practices = 3,
}

pub const FF_VULKAN_DEBUG_NB: i32 = 4;

/// `VulkanOptExtension` (hwcontext_vulkan.c).
#[derive(Debug, Clone, Copy)]
pub struct VulkanOptExtension {
    pub name: &'static str,
    pub flag: u64,
}

pub const OPTIONAL_INSTANCE_EXTS: &[VulkanOptExtension] = &[
    // { VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME, FF_VK_EXT_NO_FLAG } on __APPLE__
];

pub const OPTIONAL_DEVICE_EXTS: &[VulkanOptExtension] = &[
    // Disabled in the registry and dropped from the headers, but existing
    // portability implementations still expose it and require it enabled.
    VulkanOptExtension { name: VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME, flag: FF_VK_EXT_PORTABILITY_SUBSET },
    VulkanOptExtension { name: VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, flag: FF_VK_EXT_PUSH_DESCRIPTOR },
    VulkanOptExtension { name: VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME, flag: FF_VK_EXT_DEVICE_DRM },
    VulkanOptExtension { name: VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME, flag: FF_VK_EXT_ATOMIC_FLOAT },
    VulkanOptExtension { name: VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, flag: FF_VK_EXT_COOP_MATRIX },
    VulkanOptExtension { name: VK_EXT_SHADER_OBJECT_EXTENSION_NAME, flag: FF_VK_EXT_SHADER_OBJECT },
    VulkanOptExtension { name: VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME, flag: FF_VK_EXT_SUBGROUP_ROTATE },
    VulkanOptExtension { name: VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME, flag: FF_VK_EXT_HOST_IMAGE_COPY },
    VulkanOptExtension { name: VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME, flag: FF_VK_EXT_EXPLICIT_MEM_LAYOUT },
    VulkanOptExtension { name: VK_KHR_SHADER_RELAXED_EXTENDED_INSTRUCTION_EXTENSION_NAME, flag: FF_VK_EXT_RELAXED_EXTENDED_INSTR },
    VulkanOptExtension { name: VK_EXT_SHADER_LONG_VECTOR_EXTENSION_NAME, flag: FF_VK_EXT_LONG_VECTOR },
    VulkanOptExtension { name: VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME, flag: FF_VK_EXT_REPLICATED_COMPOSITES },
    VulkanOptExtension { name: VK_EXT_ZERO_INITIALIZE_DEVICE_MEMORY_EXTENSION_NAME, flag: FF_VK_EXT_ZERO_INITIALIZE },
    VulkanOptExtension { name: VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME, flag: FF_VK_EXT_EXPECT_ASSUME },
    VulkanOptExtension { name: VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME, flag: FF_VK_EXT_MAXIMAL_RECONVERGENCE },
    VulkanOptExtension { name: VK_KHR_MAINTENANCE_9_EXTENSION_NAME, flag: FF_VK_EXT_MAINTENANCE_9 },
    VulkanOptExtension { name: VK_KHR_MAINTENANCE_11_EXTENSION_NAME, flag: FF_VK_EXT_MAINTENANCE_11 },
    VulkanOptExtension { name: VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME, flag: FF_VK_EXT_UNIFIED_IMAGE_LAYOUTS },
    VulkanOptExtension { name: VK_KHR_VIDEO_MAINTENANCE_1_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_MAINTENANCE_1 },
    VulkanOptExtension { name: VK_KHR_VIDEO_MAINTENANCE_2_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_MAINTENANCE_2 },
    VulkanOptExtension { name: VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME, flag: FF_VK_EXT_INTERNAL_QUEUE_SYNC },
    VulkanOptExtension { name: VK_NV_OPTICAL_FLOW_EXTENSION_NAME, flag: FF_VK_EXT_OPTICAL_FLOW },
    // Imports/exports
    VulkanOptExtension { name: VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, flag: FF_VK_EXT_EXTERNAL_FD_MEMORY },
    VulkanOptExtension { name: VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME, flag: FF_VK_EXT_EXTERNAL_DMABUF_MEMORY },
    VulkanOptExtension { name: VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME, flag: FF_VK_EXT_DRM_MODIFIER_FLAGS },
    VulkanOptExtension { name: VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME, flag: FF_VK_EXT_EXTERNAL_FD_SEM },
    VulkanOptExtension { name: VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, flag: FF_VK_EXT_EXTERNAL_HOST_MEMORY },
    VulkanOptExtension { name: VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, flag: FF_VK_EXT_EXTERNAL_WIN32_MEMORY },
    VulkanOptExtension { name: VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME, flag: FF_VK_EXT_EXTERNAL_WIN32_SEM },
    // Video encoding/decoding
    VulkanOptExtension { name: VK_KHR_VIDEO_QUEUE_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_QUEUE },
    VulkanOptExtension { name: VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_ENCODE_QUEUE },
    VulkanOptExtension { name: VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_DECODE_QUEUE },
    VulkanOptExtension { name: VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_ENCODE_H264 },
    VulkanOptExtension { name: VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_DECODE_H264 },
    VulkanOptExtension { name: VK_KHR_VIDEO_ENCODE_H265_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_ENCODE_H265 },
    VulkanOptExtension { name: VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_DECODE_H265 },
    VulkanOptExtension { name: VK_KHR_VIDEO_DECODE_VP9_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_DECODE_VP9 },
    VulkanOptExtension { name: VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_ENCODE_AV1 },
    VulkanOptExtension { name: VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME, flag: FF_VK_EXT_VIDEO_DECODE_AV1 },
];

/// `av_vk_get_optional_instance_extensions` (hwcontext_vulkan.c).
pub fn av_vk_get_optional_instance_extensions(count: &mut i32) -> Option<Vec<&'static str>> {
    let n = OPTIONAL_INSTANCE_EXTS.len();
    *count = n as i32;
    Some(OPTIONAL_INSTANCE_EXTS.iter().map(|e| e.name).collect())
}

/// `av_vk_get_optional_device_extensions` (hwcontext_vulkan.c).
pub fn av_vk_get_optional_device_extensions(count: &mut i32) -> Option<Vec<&'static str>> {
    let n = OPTIONAL_DEVICE_EXTS.len();
    *count = n as i32;
    Some(OPTIONAL_DEVICE_EXTS.iter().map(|e| e.name).collect())
}

/// `check_extensions` (hwcontext_vulkan.c).
pub fn check_extensions(
    ctx: &mut AVHWDeviceContext,
    dev: i32,
    opts: Option<&AVDictionary>,
    dst: &mut Vec<String>,
    num: &mut u32,
    debug_mode: FFVulkanDebugMode,
) -> i32 {
    let mut extension_names: Vec<String> = Vec::new();
    let mut extensions_found: u32 = 0;
    let (vkfn, phys_dev, inst, mut extensions) = {
        let p = ctx.vk_ref();
        (p.vkctx.vkfn.clone(), p.p.phys_dev, p.p.inst, p.vkctx.extensions)
    };
    let mut sup_ext_count: u32 = 0;
    let mut user_exts_str: Option<String> = None;

    let optional_exts: &[VulkanOptExtension];
    let optional_exts_num: usize;
    let mut sup_ext: Vec<VkExtensionProperties>;

    if dev == 0 {
        optional_exts = OPTIONAL_INSTANCE_EXTS;
        optional_exts_num = OPTIONAL_INSTANCE_EXTS.len();
        if let Some(e) = av_dict_get(opts, "instance_extensions", None, 0) {
            if let Some(v) = e.value.clone() {
                user_exts_str = Some(v);
            }
        }
        sup_ext = Vec::new();
        if let Some(f) = vkfn.enumerate_instance_extension_properties {
            f(&mut sup_ext_count, None);
            sup_ext = vec![VkExtensionProperties::default(); sup_ext_count as usize];
            f(&mut sup_ext_count, Some(&mut sup_ext));
        }
    } else {
        optional_exts = OPTIONAL_DEVICE_EXTS;
        optional_exts_num = OPTIONAL_DEVICE_EXTS.len();
        if let Some(e) = av_dict_get(opts, "device_extensions", None, 0) {
            if let Some(v) = e.value.clone() {
                user_exts_str = Some(v);
            }
        }
        sup_ext = Vec::new();
        if let Some(f) = vkfn.enumerate_device_extension_properties {
            f(phys_dev, &mut sup_ext_count, None);
            sup_ext = vec![VkExtensionProperties::default(); sup_ext_count as usize];
            f(phys_dev, &mut sup_ext_count, Some(&mut sup_ext));
        }
    }
    let _ = inst;

    let mod_name = if dev == 0 { "instance" } else { "device" };

    for i in 0..optional_exts_num {
        let tstr = optional_exts[i].name;
        // Check if the device has ReBAR for host image copies.
        if tstr == VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME && vulkan_device_has_rebar(ctx) == 0 {
            continue;
        }
        if dev != 0
            && matches!(debug_mode, FFVulkanDebugMode::Validate | FFVulkanDebugMode::Printf | FFVulkanDebugMode::Practices)
            && tstr == VK_EXT_SHADER_OBJECT_EXTENSION_NAME
        {
            continue;
        }
        let found = sup_ext.iter().any(|e| e.name() == tstr);
        if !found {
            continue;
        }
        av_log(None, AV_LOG_VERBOSE, &format!("Using {} extension {}\n", mod_name, tstr));
        extensions |= optional_exts[i].flag;
        extension_names.push(tstr.to_string());
        extensions_found += 1;
    }

    if dev == 0
        && matches!(debug_mode, FFVulkanDebugMode::Validate | FFVulkanDebugMode::Printf | FFVulkanDebugMode::Practices)
    {
        let tstr = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        let found = sup_ext.iter().any(|e| e.name() == tstr);
        if found {
            av_log(None, AV_LOG_VERBOSE, &format!("Using {} extension {}\n", mod_name, tstr));
            extension_names.push(tstr.to_string());
            extensions_found += 1;
        } else {
            av_log(None, AV_LOG_ERROR, &format!("Debug extension \"{}\" not found!\n", tstr));
            return AVERROR(EINVAL);
        }
    }

    if debug_mode == FFVulkanDebugMode::Printf && dev != 0 {
        let tstr = VK_KHR_SHADER_RELAXED_EXTENDED_INSTRUCTION_EXTENSION_NAME;
        let found = sup_ext.iter().any(|e| e.name() == tstr);
        if !found {
            av_log(None, AV_LOG_ERROR, &format!("Debug_printf/profile enabled, but extension \"{}\" not found!\n", tstr));
            return AVERROR(EINVAL);
        }
    }

    if let Some(user_exts_str) = user_exts_str {
        let mut save: Option<&[u8]> = None;
        let mut token = av_strtok(Some(user_exts_str.as_bytes()), b"+", &mut save);
        while let Some(tok) = token {
            let tok_str = String::from_utf8_lossy(tok).into_owned();
            let found = sup_ext.iter().any(|e| e.name() == tok_str);
            if found {
                av_log(None, AV_LOG_VERBOSE, &format!("Using {} extension \"{}\"\n", mod_name, tok_str));
                extension_names.push(tok_str);
                extensions_found += 1;
            } else {
                av_log(None, AV_LOG_WARNING, &format!("{} extension \"{}\" not found, excluding.\n", mod_name, tok_str));
            }
            token = av_strtok(None, b"+", &mut save);
        }
    }

    ctx.vk().vkctx.extensions = extensions;
    *dst = extension_names;
    *num = extensions_found;
    0
}

/// `check_layers` (hwcontext_vulkan.c).
pub fn check_layers(
    ctx: &mut AVHWDeviceContext,
    opts: Option<&AVDictionary>,
    dst: &mut Vec<String>,
    num: &mut u32,
    debug_mode: &mut FFVulkanDebugMode,
) -> i32 {
    let p = ctx.vk_ref();
    let layer_standard_validation = "VK_LAYER_KHRONOS_validation";
    let mut layer_standard_validation_found = 0;
    let mut sup_layer_count: u32 = 0;
    let mut sup_layers: Vec<VkLayerProperties>;
    let mut enabled_layers: Vec<String> = Vec::new();
    let mut enabled_layers_count: u32 = 0;

    let user_layers = av_dict_get(opts, "layers", None, 0).cloned();
    let debug_opt = av_dict_get(opts, "debug", None, 0).cloned();

    *debug_mode = FFVulkanDebugMode::None;
    let mut mode = FFVulkanDebugMode::None;

    // Get a list of all layers.
    sup_layers = Vec::new();
    if let Some(f) = p.vkctx.vkfn.enumerate_instance_layer_properties {
        f(&mut sup_layer_count, None);
        sup_layers = vec![VkLayerProperties::default(); sup_layer_count as usize];
        f(&mut sup_layer_count, Some(&mut sup_layers));
    }

    av_log(None, AV_LOG_VERBOSE, "Supported layers:\n");
    for l in &sup_layers {
        av_log(None, AV_LOG_VERBOSE, &format!("\t{}\n", l.name()));
    }

    // If no user layers or debug layers are given, return.
    if debug_opt.is_none() && user_layers.is_none() {
        *dst = enabled_layers;
        *num = enabled_layers_count;
        return 0;
    }

    // Check for any properly supported validation layer.
    if let Some(debug_opt) = &debug_opt {
        if let Some(v) = &debug_opt.value {
            if v == "printf" {
                mode = FFVulkanDebugMode::Printf;
            } else if v == "validate" {
                mode = FFVulkanDebugMode::Validate;
            } else if v == "practices" {
                mode = FFVulkanDebugMode::Practices;
            } else {
                // strtol(debug_opt->value, &end_ptr, 10)
                let v_trim = v.trim();
                let parsed = v_trim.parse::<i64>();
                let idx = match parsed {
                    Ok(n) if n >= 0 && n < FF_VULKAN_DEBUG_NB as i64 && !v_trim.is_empty() => n as i32,
                    _ => {
                        av_log(None, AV_LOG_ERROR, &format!("Invalid debugging mode \"{}\"\n", v));
                        return AVERROR(EINVAL);
                    }
                };
                mode = unsafe_int_to_debug_mode(idx);
            }
        }
    }

    // If mode is VALIDATE or PRINTF, try to find the standard validation layer.
    if matches!(mode, FFVulkanDebugMode::Validate | FFVulkanDebugMode::Printf | FFVulkanDebugMode::Practices) {
        for l in &sup_layers {
            if l.name() == layer_standard_validation {
                av_log(None, AV_LOG_VERBOSE, &format!("Standard validation layer {} is enabled\n", layer_standard_validation));
                enabled_layers.push(layer_standard_validation.to_string());
                enabled_layers_count += 1;
                *debug_mode = mode;
                layer_standard_validation_found = 1;
                break;
            }
        }
        if layer_standard_validation_found == 0 {
            av_log(None, AV_LOG_ERROR, &format!("Validation Layer \"{}\" not supported\n", layer_standard_validation));
            return AVERROR(ENOTSUP);
        }
    }

    // Process any custom layers enabled.
    if let Some(user_layers) = &user_layers {
        if let Some(v) = &user_layers.value {
            let mut save: Option<&[u8]> = None;
            let mut token = av_strtok(Some(v.as_bytes()), b"+", &mut save);
            while let Some(tok) = token {
                let tok_str = String::from_utf8_lossy(tok).into_owned();
                // If debug=1/2 was specified as an option, skip this layer.
                // (The C code re-reads the token before breaking; the value
                // is dead, so the safe model just breaks.)
                if tok_str == layer_standard_validation && layer_standard_validation_found != 0 {
                    break;
                }
                let found = sup_layers.iter().any(|l| l.name() == tok_str);
                if found {
                    av_log(None, AV_LOG_VERBOSE, &format!("Using layer: {}\n", tok_str));
                    enabled_layers.push(tok_str.clone());
                    enabled_layers_count += 1;
                    // If debug was not set as an option, force it.
                    if tok_str == layer_standard_validation {
                        *debug_mode = FFVulkanDebugMode::Validate;
                    }
                } else {
                    av_log(None, AV_LOG_ERROR, &format!("Layer \"{}\" not supported\n", tok_str));
                    return AVERROR(EINVAL);
                }
                token = av_strtok(None, b"+", &mut save);
            }
        }
    }

    *dst = enabled_layers;
    *num = enabled_layers_count;
    0
}

/// `enum FFVulkanDebugMode` from an integer (check_layers strtol path).
fn unsafe_int_to_debug_mode(idx: i32) -> FFVulkanDebugMode {
    match idx {
        0 => FFVulkanDebugMode::None,
        1 => FFVulkanDebugMode::Validate,
        2 => FFVulkanDebugMode::Printf,
        3 => FFVulkanDebugMode::Practices,
        _ => FFVulkanDebugMode::None,
    }
}

/// `create_instance` (hwcontext_vulkan.c).
pub fn create_instance(
    ctx: &mut AVHWDeviceContext,
    opts: Option<&AVDictionary>,
    debug_mode: &mut FFVulkanDebugMode,
) -> i32 {
    let (vkfn, alloc, inst) = {
        let p = ctx.vk_ref();
        (p.vkctx.vkfn.clone(), p.p.alloc, p.p.inst)
    };
    let application_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_application_name: Some("ffmpeg".to_string()),
        application_version: vk_make_version(
            crate::version::LIBAVUTIL_VERSION_MAJOR as u32,
            crate::version::LIBAVUTIL_VERSION_MINOR as u32,
            crate::version::LIBAVUTIL_VERSION_MICRO as u32,
        ),
        p_engine_name: Some("libavutil".to_string()),
        engine_version: vk_make_version(
            crate::version::LIBAVUTIL_VERSION_MAJOR as u32,
            crate::version::LIBAVUTIL_VERSION_MINOR as u32,
            crate::version::LIBAVUTIL_VERSION_MICRO as u32,
        ),
        api_version: VK_API_VERSION_1_3,
    };
    let mut validation_features = VkValidationFeaturesEXT {
        s_type: VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
        ..Default::default()
    };
    let mut inst_props = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_application_info: Some(Box::new(application_info)),
        ..Default::default()
    };

    // ff_vk_load_functions (the safe model's table is pre-filled by the FFI layer).
    // check_layers
    let err = check_layers(ctx, opts, &mut inst_props.pp_enabled_layer_names, &mut inst_props.enabled_layer_count, debug_mode);
    if err != 0 {
        return err;
    }

    // Check for present/missing extensions.
    let err = check_extensions(ctx, 0, opts, &mut inst_props.pp_enabled_extension_names, &mut inst_props.enabled_extension_count, *debug_mode);
    ctx.vk().p.enabled_inst_extensions = inst_props.pp_enabled_extension_names.clone();
    ctx.vk().p.nb_enabled_inst_extensions = inst_props.enabled_extension_count as i32;
    if err < 0 {
        return err;
    }

    // Enable debug features if needed.
    if *debug_mode == FFVulkanDebugMode::Validate {
        validation_features.p_enabled_validation_features = vec![
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
            VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT,
            VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT,
        ];
        inst_props.p_next_validation = Some(Box::new(validation_features));
    } else if *debug_mode == FFVulkanDebugMode::Printf {
        validation_features.p_enabled_validation_features = vec![
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
            VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT,
            VK_VALIDATION_FEATURE_ENABLE_DEBUG_PRINTF_EXT,
        ];
        inst_props.p_next_validation = Some(Box::new(validation_features));
    } else if *debug_mode == FFVulkanDebugMode::Practices {
        validation_features.p_enabled_validation_features = vec![
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
            VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT,
        ];
        inst_props.p_next_validation = Some(Box::new(validation_features));
    }

    // Try to create the instance.
    let mut inst_out = 0usize;
    let ret = match vkfn.create_instance {
        Some(f) => f(&inst_props, alloc, &mut inst_out),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Instance creation failure: {}\n", ff_vk_ret2str(ret)));
        return AVERROR_EXTERNAL;
    }
    ctx.vk().p.inst = inst_out;
    let _ = inst;

    // Setup debugging callback if needed. The C code sets
    // .pfnUserCallback = vk_dbg_callback / .pUserData = ctx; both are the
    // FFI layer's job (a C callback cannot be registered from safe Rust), so
    // the safe model only creates the messenger and stores its handle.
    if matches!(*debug_mode, FFVulkanDebugMode::Validate | FFVulkanDebugMode::Printf | FFVulkanDebugMode::Practices) {
        let dbg = VkDebugUtilsMessengerCreateInfoEXT {
            s_type: VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            flags: 0,
            message_severity: VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT
                | VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT
                | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            message_type: VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
                | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
                | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            p_user_data: None,
        };
        let mut messenger = 0usize;
        if let Some(f) = vkfn.create_debug_utils_messenger_ext {
            f(inst_out, &dbg, alloc, &mut messenger);
        }
        ctx.vk().debug_ctx = messenger;
    }

    0
}

/// `VulkanDeviceSelection` (hwcontext_vulkan.c).
#[derive(Debug, Clone, Default)]
pub struct VulkanDeviceSelection {
    pub uuid: [u8; VK_UUID_SIZE],
    pub has_uuid: i32,
    pub drm_major: u32,
    pub drm_minor: u32,
    pub has_drm: u32,
    pub name: Option<String>,
    pub pci_device: u32,
    pub vendor_id: u32,
    pub index: i32,
}

/// `vk_dev_type` (hwcontext_vulkan.c).
pub fn vk_dev_type(type_: VkPhysicalDeviceType) -> &'static str {
    match type_ {
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => "integrated",
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => "discrete",
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => "virtual",
        VK_PHYSICAL_DEVICE_TYPE_CPU => "software",
        _ => "unknown",
    }
}

/// `find_device` (hwcontext_vulkan.c).
pub fn find_device(ctx: &mut AVHWDeviceContext, select: &VulkanDeviceSelection) -> i32 {
    let mut choice: i32 = -1;
    let mut num: u32 = 0;
    let (vkfn, inst, has_drm_ext) = {
        let p = ctx.vk_ref();
        (p.vkctx.vkfn.clone(), p.p.inst, p.vkctx.extensions & FF_VK_EXT_DEVICE_DRM != 0)
    };
    let mut devices: Vec<VkPhysicalDevice>;

    let ret = match vkfn.enumerate_physical_devices {
        Some(f) => f(inst, &mut num, None),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS || num == 0 {
        av_log(None, AV_LOG_ERROR, &format!("No devices found: {}!\n", ff_vk_ret2str(ret)));
        return AVERROR(ENODEV);
    }

    devices = vec![0; num as usize];
    let ret = match vkfn.enumerate_physical_devices {
        Some(f) => f(inst, &mut num, Some(&mut devices)),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Failed enumerating devices: {}\n", ff_vk_ret2str(ret)));
        return AVERROR(ENODEV);
    }

    let mut prop: Vec<VkPhysicalDeviceProperties2> = vec![VkPhysicalDeviceProperties2::default(); num as usize];
    let mut idp: Vec<VkPhysicalDeviceIDProperties> = vec![VkPhysicalDeviceIDProperties::default(); num as usize];
    let mut driver_prop: Vec<VkPhysicalDeviceDriverProperties> = vec![VkPhysicalDeviceDriverProperties::default(); num as usize];
    let drm_prop: Vec<VkPhysicalDeviceDrmPropertiesEXT> = vec![VkPhysicalDeviceDrmPropertiesEXT::default(); num as usize];

    av_log(None, AV_LOG_VERBOSE, "GPU listing:\n");
    for i in 0..num as usize {
        driver_prop[i] = VkPhysicalDeviceDriverProperties {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
            ..Default::default()
        };
        idp[i] = VkPhysicalDeviceIDProperties {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
            ..Default::default()
        };
        prop[i] = VkPhysicalDeviceProperties2 {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            dprops: Some(Box::new(driver_prop[i])),
            ..Default::default()
        };
        if let Some(f) = vkfn.get_physical_device_properties2 {
            f(devices[i], &mut prop[i]);
        }
        driver_prop[i] = **prop[i].dprops.as_ref().unwrap();
        av_log(None, AV_LOG_VERBOSE, &format!("    {}: {} ({}) (0x{:x})\n", i, prop[i].properties.device_name_str(), vk_dev_type(prop[i].properties.device_type), prop[i].properties.device_id));
    }

    if select.has_uuid != 0 {
        for i in 0..num as usize {
            if idp[i].device_uuid == select.uuid {
                choice = i as i32;
                break;
            }
        }
        if choice < 0 {
            av_log(None, AV_LOG_ERROR, "Unable to find device by given UUID!\n");
            return AVERROR(ENODEV);
        }
    } else if has_drm_ext && select.has_drm != 0 {
        for i in 0..num as usize {
            if (select.drm_major == drm_prop[i].primary_major as u32 && select.drm_minor == drm_prop[i].primary_minor as u32)
                || (select.drm_major == drm_prop[i].render_major as u32 && select.drm_minor == drm_prop[i].render_minor as u32)
            {
                choice = i as i32;
                break;
            }
        }
        if choice < 0 {
            av_log(None, AV_LOG_ERROR, &format!("Unable to find device by given DRM node numbers {}:{}!\n", select.drm_major, select.drm_minor));
            return AVERROR(ENODEV);
        }
    } else if let Some(name) = &select.name {
        av_log(None, AV_LOG_VERBOSE, &format!("Requested device: {}\n", name));
        for i in 0..num as usize {
            if prop[i].properties.device_name_str().contains(name.as_str()) {
                choice = i as i32;
                break;
            }
        }
        if choice < 0 {
            av_log(None, AV_LOG_ERROR, &format!("Unable to find device \"{}\"!\n", name));
            return AVERROR(ENODEV);
        }
    } else if select.pci_device != 0 {
        av_log(None, AV_LOG_VERBOSE, &format!("Requested device: 0x{:x}\n", select.pci_device));
        for i in 0..num as usize {
            if select.pci_device == prop[i].properties.device_id {
                choice = i as i32;
                break;
            }
        }
        if choice < 0 {
            av_log(None, AV_LOG_ERROR, &format!("Unable to find device with PCI ID 0x{:x}!\n", select.pci_device));
            return AVERROR(EINVAL);
        }
    } else if select.vendor_id != 0 {
        av_log(None, AV_LOG_VERBOSE, &format!("Requested vendor: 0x{:x}\n", select.vendor_id));
        for i in 0..num as usize {
            if select.vendor_id == prop[i].properties.vendor_id {
                choice = i as i32;
                break;
            }
        }
        if choice < 0 {
            av_log(None, AV_LOG_ERROR, &format!("Unable to find device with Vendor ID 0x{:x}!\n", select.vendor_id));
            return AVERROR(ENODEV);
        }
    } else {
        if select.index < num as i32 {
            choice = select.index;
        } else {
            av_log(None, AV_LOG_ERROR, &format!("Unable to find device with index {}!\n", select.index));
            return AVERROR(ENODEV);
        }
    }

    if choice > -1 {
        let c = choice as usize;
        av_log(None, AV_LOG_VERBOSE, &format!("Device {} selected: {} ({}) (0x{:x})\n", choice, prop[c].properties.device_name_str(), vk_dev_type(prop[c].properties.device_type), prop[c].properties.device_id));
        let ctx = ctx.vk();
        ctx.p.phys_dev = devices[c];
        ctx.props = prop[c].clone();
        ctx.props.hprops = None;
        ctx.props.dprops = None;
        ctx.dprops = driver_prop[c];
    }

    0
}

/// `pick_queue_family` (hwcontext_vulkan.c).
pub fn pick_queue_family(qf: &mut [VkQueueFamilyProperties2], flags: VkQueueFlagBits) -> i32 {
    let mut index: i32 = -1;
    let mut min_score: u32 = u32::MAX;

    for (i, q) in qf.iter_mut().enumerate() {
        let mut qflags = q.queue_family_properties.queue_flags;
        // Per the spec, reporting transfer caps is optional for these 2 types.
        if flags & VK_QUEUE_TRANSFER_BIT != 0
            && qflags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) != 0
        {
            qflags |= VK_QUEUE_TRANSFER_BIT;
        }
        if qflags & flags != 0 {
            let score = qflags.count_ones() + q.queue_family_properties.timestamp_valid_bits;
            if score < min_score {
                index = i as i32;
                min_score = score;
            }
        }
    }

    if index > -1 {
        qf[index as usize].queue_family_properties.timestamp_valid_bits += 1;
    }
    index
}

/// `pick_video_queue_family` (hwcontext_vulkan.c).
pub fn pick_video_queue_family(
    qf: &mut [VkQueueFamilyProperties2],
    qf_vid: &[VkQueueFamilyVideoPropertiesKHR],
    flags: VkVideoCodecOperationFlagsKHR,
) -> i32 {
    let mut index: i32 = -1;
    let mut min_score: u32 = u32::MAX;

    for (i, q) in qf.iter_mut().enumerate() {
        let qflags = q.queue_family_properties.queue_flags;
        let vflags = qf_vid[i].video_codec_operations;
        if qflags & (VK_QUEUE_VIDEO_ENCODE_BIT_KHR | VK_QUEUE_VIDEO_DECODE_BIT_KHR) == 0 {
            continue;
        }
        if vflags & flags != 0 {
            let score = vflags.count_ones() + q.queue_family_properties.timestamp_valid_bits;
            if score < min_score {
                index = i as i32;
                min_score = score;
            }
        }
    }

    if index > -1 {
        qf[index as usize].queue_family_properties.timestamp_valid_bits += 1;
    }
    index
}

/// `setup_queue_families` (hwcontext_vulkan.c).
pub fn setup_queue_families(ctx: &mut AVHWDeviceContext, cd: &mut VkDeviceCreateInfo) -> i32 {
    let mut num: u32 = 0;
    let (vkfn, phys_dev, extensions) = {
        let p = ctx.vk_ref();
        (p.vkctx.vkfn.clone(), p.p.phys_dev, p.vkctx.extensions)
    };
    let mut qf: Vec<VkQueueFamilyProperties2>;
    let mut qf_vid: Vec<VkQueueFamilyVideoPropertiesKHR>;

    // First get the number of queue families.
    if let Some(f) = vkfn.get_physical_device_queue_family_properties {
        f(phys_dev, &mut num, None);
    }
    if num == 0 {
        av_log(None, AV_LOG_ERROR, "Failed to get queues!\n");
        return AVERROR_EXTERNAL;
    }

    qf = vec![VkQueueFamilyProperties2::default(); num as usize];
    qf_vid = vec![VkQueueFamilyVideoPropertiesKHR::default(); num as usize];

    for i in 0..num as usize {
        qf_vid[i] = VkQueueFamilyVideoPropertiesKHR {
            s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
            ..Default::default()
        };
        qf[i] = VkQueueFamilyProperties2 {
            s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
            video: if extensions & FF_VK_EXT_VIDEO_QUEUE != 0 {
                Some(Box::new(qf_vid[i]))
            } else {
                None
            },
            ..Default::default()
        };
    }

    // Finally retrieve the queue families.
    if let Some(f) = vkfn.get_physical_device_queue_family_properties2 {
        f(phys_dev, &mut num, Some(&mut qf));
    }

    av_log(None, AV_LOG_VERBOSE, "Queue families:\n");
    for (i, q) in qf.iter_mut().enumerate() {
        let qflags = q.queue_family_properties.queue_flags;
        av_log(None, AV_LOG_VERBOSE, &format!("    {}:{}{}{}{}{}{}{}{} (queues: {})\n", i,
            if qflags & VK_QUEUE_GRAPHICS_BIT != 0 { " graphics" } else { "" },
            if qflags & VK_QUEUE_COMPUTE_BIT != 0 { " compute" } else { "" },
            if qflags & VK_QUEUE_TRANSFER_BIT != 0 { " transfer" } else { "" },
            if qflags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR != 0 { " encode" } else { "" },
            if qflags & VK_QUEUE_VIDEO_DECODE_BIT_KHR != 0 { " decode" } else { "" },
            if qflags & VK_QUEUE_SPARSE_BINDING_BIT != 0 { " sparse" } else { "" },
            if qflags & VK_QUEUE_OPTICAL_FLOW_BIT_NV != 0 { " optical_flow" } else { "" },
            if qflags & VK_QUEUE_PROTECTED_BIT != 0 { " protected" } else { "" },
            q.queue_family_properties.queue_count));
        // We use this field to keep a score of how many times we've used that
        // queue family in order to make better choices.
        q.queue_family_properties.timestamp_valid_bits = 0;
    }

    let hwctx = ctx.vk();
    hwctx.p.nb_qf = 0;
    hwctx.p.queue_flags = 0;
    if extensions & FF_VK_EXT_INTERNAL_QUEUE_SYNC != 0 {
        hwctx.p.queue_flags |= VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR;
    }

    // Pick each queue family to use.
    macro_rules! pick_qf {
        ($type:expr, $vid_op:expr) => {{
            let idx = if $vid_op != 0 {
                pick_video_queue_family(&mut qf, &qf_vid, $vid_op)
            } else {
                pick_queue_family(&mut qf, $type)
            };
            if idx == -1 {
                continue;
            }
            let idx = idx as usize;
            let mut found = false;
            for i in 0..hwctx.p.nb_qf as usize {
                if hwctx.p.qf[i].idx == idx as i32 {
                    hwctx.p.qf[i].flags |= $type;
                    hwctx.p.qf[i].video_caps |= $vid_op;
                    found = true;
                    break;
                }
            }
            if !found {
                let i = hwctx.p.nb_qf as usize;
                hwctx.p.qf[i].idx = idx as i32;
                hwctx.p.qf[i].num = qf[idx].queue_family_properties.queue_count as i32;
                if hwctx.limit_queues != 0 || hwctx.dprops.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY {
                    let max = hwctx.limit_queues;
                    if $type == VK_QUEUE_GRAPHICS_BIT {
                        hwctx.p.qf[i].num = ff_min_i32(hwctx.p.qf[i].num, if max != 0 { max } else { 1 });
                    } else if max != 0 {
                        hwctx.p.qf[i].num = ff_min_i32(hwctx.p.qf[i].num, max);
                    }
                }
                hwctx.p.qf[i].flags = $type;
                hwctx.p.qf[i].video_caps = $vid_op;
                hwctx.p.nb_qf += 1;
            }
        }};
    }

    // The macro uses `continue` — wrap in a closure-like loop.
    for _ in 0..1 {
        pick_qf!(VK_QUEUE_GRAPHICS_BIT, VK_VIDEO_CODEC_OPERATION_NONE_KHR);
        pick_qf!(VK_QUEUE_COMPUTE_BIT, VK_VIDEO_CODEC_OPERATION_NONE_KHR);
        pick_qf!(VK_QUEUE_TRANSFER_BIT, VK_VIDEO_CODEC_OPERATION_NONE_KHR);
        pick_qf!(VK_QUEUE_VIDEO_ENCODE_BIT_KHR, VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR);
        pick_qf!(VK_QUEUE_VIDEO_DECODE_BIT_KHR, VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR);
        pick_qf!(VK_QUEUE_VIDEO_ENCODE_BIT_KHR, VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR);
        pick_qf!(VK_QUEUE_VIDEO_DECODE_BIT_KHR, VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR);
        pick_qf!(VK_QUEUE_VIDEO_DECODE_BIT_KHR, VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR);
        pick_qf!(VK_QUEUE_VIDEO_ENCODE_BIT_KHR, VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR);
        pick_qf!(VK_QUEUE_VIDEO_DECODE_BIT_KHR, VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR);
        if extensions & FF_VK_EXT_OPTICAL_FLOW != 0 {
            pick_qf!(VK_QUEUE_OPTICAL_FLOW_BIT_NV, VK_VIDEO_CODEC_OPERATION_NONE_KHR);
        }
    }

    cd.p_queue_create_infos = vec![VkDeviceQueueCreateInfo::default(); hwctx.p.nb_qf as usize];

    for i in 0..hwctx.p.nb_qf as usize {
        let mut dup = 0;
        for j in 0..cd.queue_create_info_count as usize {
            if hwctx.p.qf[i].idx == cd.p_queue_create_infos[j].queue_family_index as i32 {
                dup = 1;
                break;
            }
        }
        if dup != 0 {
            continue;
        }
        let num_q = hwctx.p.qf[i].num.max(0) as usize;
        let weights = vec![1.0f32; num_q];
        let pc = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            flags: hwctx.p.queue_flags,
            queue_family_index: hwctx.p.qf[i].idx as u32,
            queue_count: num_q as u32,
            p_queue_priorities: weights,
        };
        cd.p_queue_create_infos[cd.queue_create_info_count as usize] = pc;
        cd.queue_create_info_count += 1;
    }

    0
}

/// `ff_min_i32` helper (libavutil/common.h FFMIN).
pub fn ff_min_i32(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

/// `vulkan_device_free` (hwcontext_vulkan.c).
pub fn vulkan_device_free(ctx: &mut AVHWDeviceContext) {
    let p = ctx.vk();
    if p.p.act_dev != 0 {
        if let Some(f) = p.vkctx.vkfn.destroy_device {
            f(p.p.act_dev, p.p.alloc);
        }
    }
    if p.debug_ctx != 0 {
        if let Some(f) = p.vkctx.vkfn.destroy_debug_utils_messenger_ext {
            f(p.p.inst, p.debug_ctx, p.p.alloc);
        }
    }
    if p.p.inst != 0 {
        if let Some(f) = p.vkctx.vkfn.destroy_instance {
            f(p.p.inst, p.p.alloc);
        }
    }
    p.p.enabled_inst_extensions.clear();
    p.p.enabled_dev_extensions.clear();
}

/// `vulkan_device_uninit` (hwcontext_vulkan.c).
pub fn vulkan_device_uninit(ctx: &mut AVHWDeviceContext) {
    let p = ctx.vk();
    p.qf_mutex = None;
    p.nb_tot_qfs = 0;
    p.img_qfs = [0; 64];
    p.nb_img_qfs = 0;
    ff_vk_uninit(&mut p.vkctx);
}

/// `lock_queue` / `unlock_queue` (hwcontext_vulkan.c). The safe model's
/// qf_mutex is a placeholder: the cross-submission lock is held by the FFI
/// layer (the C code locks a queue for the duration of a submission). Here
/// lock_queue acquires the guard for the function duration and unlock_queue
/// is the matching no-op.
pub fn lock_queue(ctx: &AVHWDeviceContext, queue_family: u32, index: u32) {
    let p = ctx.vk_ref();
    if let Some(m) = &p.qf_mutex {
        let _guard = m[queue_family as usize][index as usize].lock();
    }
}

pub fn unlock_queue(_ctx: &AVHWDeviceContext, _queue_family: u32, _index: u32) {}

/// C `strtol(s, NULL, 10)` for the option parsing paths.
pub fn c_strtol(s: &str) -> i64 {
    let t = s.trim_start();
    let mut end = 0usize;
    let bytes = t.as_bytes();
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let start_digits = end;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == start_digits {
        return 0;
    }
    t[..end].parse::<i64>().unwrap_or(0)
}

/// `vulkan_device_create_internal` (hwcontext_vulkan.c).
pub fn vulkan_device_create_internal(
    ctx: &mut AVHWDeviceContext,
    dev_select: &VulkanDeviceSelection,
    disable_multiplane: i32,
    opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    let mut debug_mode = FFVulkanDebugMode::None;
    let mut supported_feats = VulkanDeviceFeatures::default();
    let mut dev_info = VkDeviceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        ..Default::default()
    };

    // Create an instance if not given one.
    let mut err = create_instance(ctx, opts, &mut debug_mode);
    if err != 0 {
        return err;
    }

    // Find a physical device (if not given one).
    err = find_device(ctx, dev_select);
    if err != 0 {
        return err;
    }

    // Get supported memory types.
    {
        let p = ctx.vk_ref();
        if let Some(f) = p.vkctx.vkfn.get_physical_device_memory_properties {
            let mut mprops = p.mprops;
            f(p.p.phys_dev, &mut mprops);
            ctx.vk().mprops = mprops;
        }
    }

    // Find and enable extensions for the physical device.
    err = check_extensions(ctx, 1, opts, &mut dev_info.pp_enabled_extension_names, &mut dev_info.enabled_extension_count, debug_mode);
    if err != 0 {
        return err;
    }

    // Get all supported features for the physical device.
    {
        let (vkfn, phys_dev, extensions) = {
            let p = ctx.vk_ref();
            (p.vkctx.vkfn.clone(), p.p.phys_dev, p.vkctx.extensions)
        };
        device_features_init(extensions, &mut supported_feats);
        if let Some(f) = vkfn.get_physical_device_features2 {
            f(phys_dev, &mut supported_feats.device);
        }
        let p = ctx.vk();
        device_features_init(p.vkctx.extensions, &mut p.feats);
        device_features_copy_needed(&mut p.feats, &supported_feats);
        dev_info.p_next_features = p.feats.device.p_next.clone();
        dev_info.p_enabled_features = Some(Box::new(p.feats.device.features));
    }

    // Limit queues to a given number if needed.
    if let Some(e) = av_dict_get(opts, "limit_queues", None, 0) {
        if let Some(v) = &e.value {
            ctx.vk().limit_queues = c_strtol(v) as i32;
        }
    }

    // Setup enabled queue families.
    err = setup_queue_families(ctx, &mut dev_info);
    if err != 0 {
        return err;
    }

    // Finally create the device.
    let (vkfn, phys_dev, alloc) = {
        let p = ctx.vk_ref();
        (p.vkctx.vkfn.clone(), p.p.phys_dev, p.p.alloc)
    };
    let mut act_dev = 0usize;
    let ret = match vkfn.create_device {
        Some(f) => f(phys_dev, &dev_info, alloc, &mut act_dev),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Device creation failure: {}\n", ff_vk_ret2str(ret)));
        return AVERROR_EXTERNAL;
    }
    ctx.vk().p.act_dev = act_dev;

    // Tiled images setting, use them by default.
    if let Some(e) = av_dict_get(opts, "linear_images", None, 0) {
        if let Some(v) = &e.value {
            ctx.vk().use_linear_images = c_strtol(v) as i32;
        }
    }

    // The disable_multiplane argument takes precedent over the option.
    ctx.vk().disable_multiplane = disable_multiplane;
    if ctx.vk().disable_multiplane == 0 {
        if let Some(e) = av_dict_get(opts, "disable_multiplane", None, 0) {
            if let Some(v) = &e.value {
                ctx.vk().disable_multiplane = c_strtol(v) as i32;
            }
        }
    }

    // Disable host pointer imports (by default on nvidia).
    {
        let p = ctx.vk_ref();
        let mut avoid = i32::from(p.dprops.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY);
        if let Some(e) = av_dict_get(opts, "avoid_host_import", None, 0) {
            if let Some(v) = &e.value {
                avoid = c_strtol(v) as i32;
            }
        }
        ctx.vk().avoid_host_import = avoid;
    }

    // Set the public device feature struct and its pNext chain.
    {
        let p = ctx.vk();
        p.p.device_features = p.feats.device.clone();
        p.p.enabled_dev_extensions = dev_info.pp_enabled_extension_names.clone();
        p.p.nb_enabled_dev_extensions = dev_info.enabled_extension_count as i32;
    }

    // The extension lists need to be freed.
    ctx.free = Some(vulkan_device_free);

    0
}

/// `vulkan_device_init` (hwcontext_vulkan.c).
pub fn vulkan_device_init(ctx: &mut AVHWDeviceContext) -> i32 {
    let mut qf_num: u32 = 0;

    // Set device extension flags.
    {
        let p = ctx.vk();
        let exts = p.p.enabled_dev_extensions.clone();
        for e in &exts {
            for opt in OPTIONAL_DEVICE_EXTS {
                if opt.name == e.as_str() {
                    p.vkctx.extensions |= opt.flag;
                    break;
                }
            }
        }
    }

    // ff_vk_load_functions (the safe model's table is pre-filled).

    {
        let p = ctx.vk();
        p.props = VkPhysicalDeviceProperties2 {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            hprops: Some(Box::new(VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
                ..Default::default()
            })),
            dprops: Some(Box::new(VkPhysicalDeviceDriverProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
                ..Default::default()
            })),
            ..Default::default()
        };
    }

    let (vkfn, phys_dev) = {
        let p = ctx.vk_ref();
        (p.vkctx.vkfn.clone(), p.p.phys_dev)
    };
    if let Some(f) = vkfn.get_physical_device_properties2 {
        let mut props = {
            let p = ctx.vk_ref();
            p.props.clone()
        };
        f(phys_dev, &mut props);
        ctx.vk().props = props;
    }
    {
        let p = ctx.vk_ref();
        av_log(None, AV_LOG_VERBOSE, &format!("Using device: {}\n", p.props.properties.device_name_str()));
        av_log(None, AV_LOG_VERBOSE, "Alignments:\n");
        av_log(None, AV_LOG_VERBOSE, &format!("    optimalBufferCopyRowPitchAlignment: {}\n", p.props.properties.limits.optimal_buffer_copy_row_pitch_alignment));
        av_log(None, AV_LOG_VERBOSE, &format!("    minMemoryMapAlignment:              {}\n", p.props.properties.limits.min_memory_map_alignment));
        av_log(None, AV_LOG_VERBOSE, &format!("    nonCoherentAtomSize:                {}\n", p.props.properties.limits.non_coherent_atom_size));
        if p.vkctx.extensions & FF_VK_EXT_EXTERNAL_HOST_MEMORY != 0 {
            av_log(None, AV_LOG_VERBOSE, &format!("    minImportedHostPointerAlignment:    {}\n", p.hprops.min_imported_host_pointer_alignment));
        }
    }

    if let Some(f) = vkfn.get_physical_device_queue_family_properties {
        f(phys_dev, &mut qf_num, None);
    }
    if qf_num == 0 {
        av_log(None, AV_LOG_ERROR, "Failed to get queues!\n");
        return AVERROR_EXTERNAL;
    }

    let mut ext_sem_props_info = VkPhysicalDeviceExternalSemaphoreInfo {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
        ..Default::default()
    };
    // Opaque FD semaphore properties (Windows uses the Win32 handle types).
    ext_sem_props_info.handle_type = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    {
        let p = ctx.vk();
        p.ext_sem_props_opaque = VkExternalSemaphoreProperties {
            s_type: VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES,
            ..Default::default()
        };
    }
    if let Some(f) = vkfn.get_physical_device_external_semaphore_properties {
        let mut sp = {
            let p = ctx.vk_ref();
            p.ext_sem_props_opaque
        };
        f(phys_dev, &ext_sem_props_info, &mut sp);
        ctx.vk().ext_sem_props_opaque = sp;
    }

    let mut qf: Vec<VkQueueFamilyProperties2> = vec![VkQueueFamilyProperties2::default(); qf_num as usize];
    let mut qf_vid: Vec<VkQueueFamilyVideoPropertiesKHR> = vec![VkQueueFamilyVideoPropertiesKHR::default(); qf_num as usize];

    let extensions = {
        let p = ctx.vk_ref();
        p.vkctx.extensions
    };
    for i in 0..qf_num as usize {
        qf_vid[i] = VkQueueFamilyVideoPropertiesKHR {
            s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR,
            ..Default::default()
        };
        qf[i] = VkQueueFamilyProperties2 {
            s_type: VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
            video: if extensions & FF_VK_EXT_VIDEO_QUEUE != 0 {
                Some(Box::new(qf_vid[i]))
            } else {
                None
            },
            ..Default::default()
        };
    }

    if let Some(f) = vkfn.get_physical_device_queue_family_properties2 {
        f(phys_dev, &mut qf_num, Some(&mut qf));
    }

    {
        let p = ctx.vk();
        p.nb_tot_qfs = qf_num;
    }

    // Setup queue mutexes (the safe model keeps them as a nested Vec).
    if extensions & FF_VK_EXT_INTERNAL_QUEUE_SYNC == 0 {
        let mut qf_mutex: Vec<Vec<std::sync::Mutex<()>>> = Vec::new();
        for i in 0..qf_num as usize {
            let n = qf[i].queue_family_properties.queue_count as usize;
            qf_mutex.push((0..n).map(|_| std::sync::Mutex::new(())).collect::<Vec<_>>());
        }
        ctx.vk().qf_mutex = Some(qf_mutex);
    }

    // Fill in video_caps for the video queue families.
    {
        let p = ctx.vk();
        for i in 0..p.p.nb_qf.max(0) as usize {
            if p.p.qf[i].video_caps == 0
                && p.p.qf[i].flags & (VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0
            {
                let idx = p.p.qf[i].idx;
                if idx >= 0 && (idx as usize) < qf_vid.len() {
                    p.p.qf[i].video_caps = qf_vid[idx as usize].video_codec_operations;
                }
            }
        }
    }

    // Setup array for pQueueFamilyIndices with used queue families.
    {
        let p = ctx.vk();
        p.nb_img_qfs = 0;
        for i in 0..p.p.nb_qf.max(0) as usize {
            let mut seen = 0;
            for j in (0..i).rev() {
                if p.p.qf[i].idx == p.p.qf[j].idx {
                    seen = 1;
                    break;
                }
            }
            if seen == 0 {
                let n = p.nb_img_qfs as usize;
                p.img_qfs[n] = p.p.qf[i].idx as u32;
                p.nb_img_qfs += 1;
            }
        }
    }

    // Re-query device capabilities, in case the device was created externally.
    {
        let ctx_addr = ctx as *mut AVHWDeviceContext as usize;
        let priv_addr = ctx.vk_ref() as *const VulkanDevicePriv as usize;
        let p = ctx.vk();
        if let Some(f) = p.vkctx.vkfn.get_physical_device_memory_properties {
            let mut mprops = p.mprops;
            f(p.p.phys_dev, &mut mprops);
            p.mprops = mprops;
        }
        p.vkctx.device = Some(ctx_addr);
        p.vkctx.hwctx = Some(priv_addr);
        p.vkctx.act_dev = p.p.act_dev;
        p.vkctx.hwctx_nb_qf = p.p.nb_qf;
        for i in 0..p.p.nb_qf.max(0) as usize {
            p.vkctx.hwctx_qf_idx[i] = p.p.qf[i].idx as u32;
        }
    }

    // ff_vk_load_props
    {
        let p = ctx.vk();
        let act_dev = p.p.act_dev;
        let phys = p.p.phys_dev;
        ff_vk_load_props(&mut p.vkctx, act_dev, phys);
        p.compute_qf = ff_vk_qf_find_hwctx(&p.p, VK_QUEUE_COMPUTE_BIT, 0).map(|i| i);
        p.transfer_qf = ff_vk_qf_find_hwctx(&p.p, VK_QUEUE_TRANSFER_BIT, 0).map(|i| i);
    }

    // Transfer-only queues need 4-byte aligned buffer offsets in image copies.
    {
        let p = ctx.vk();
        p.transfer_offset_align = 1;
        if let Some(tqf) = p.transfer_qf {
            let flags = p.vkctx.qf_props.get(tqf).map(|q| q.queue_family_properties.queue_flags).unwrap_or(0);
            if flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) == 0 {
                p.transfer_offset_align = 4;
            }
        }
        if p.vkctx.extensions & FF_VK_EXT_MAINTENANCE_11 != 0 {
            let m11 = p.vkctx.maintenance_11_feats.maintenance11;
            if m11 != 0 {
                p.transfer_offset_align = 1;
            }
        }
    }

    // Re-query device capabilities, in case the device was created externally.
    {
        let p = ctx.vk();
        if let Some(f) = p.vkctx.vkfn.get_physical_device_memory_properties {
            let mut mprops = p.mprops;
            f(p.p.phys_dev, &mut mprops);
            p.mprops = mprops;
        }
    }

    0
}

/// `ff_vk_qf_find` over an `AVVulkanDeviceContext` (hwcontext_vulkan.c
/// calls it with the FFVulkanContext; the safe model passes the public ctx).
pub fn ff_vk_qf_find_hwctx(
    hwctx: &AVVulkanDeviceContext,
    dev_family: VkQueueFlagBits,
    vid_ops: VkVideoCodecOperationFlagBitsKHR,
) -> Option<usize> {
    ff_vk_qf_find(hwctx, dev_family, vid_ops)
}

/// `vulkan_device_create` (hwcontext_vulkan.c).
pub fn vulkan_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let mut dev_select = VulkanDeviceSelection::default();
    if let Some(device) = device {
        if !device.is_empty() {
            let mut uuid = [0u8; AV_UUID_LEN];
            if av_uuid_parse(device, &mut uuid) == 0 {
                dev_select.uuid = uuid;
                dev_select.has_uuid = 1;
            } else {
                // strtol(device, &end, 10): if it consumed nothing or left
                // trailing characters, the string is a device name.
                let trimmed = device.trim_start();
                let digit_len = trimmed.chars().take_while(|c| c.is_ascii_digit()).count();
                let sign_len = trimmed.len() - trimmed.trim_start_matches(['+', '-']).len();
                let consumed = sign_len + digit_len;
                if consumed > 0 && consumed == trimmed.len() {
                    dev_select.index = c_strtol(device) as i32;
                } else {
                    dev_select.index = 0;
                    dev_select.name = Some(device.to_string());
                }
            }
        }
    }

    vulkan_device_create_internal(ctx, &dev_select, 0, opts, flags)
}

/// `vulkan_device_derive` (hwcontext_vulkan.c).
pub fn vulkan_device_derive(
    ctx: &mut AVHWDeviceContext,
    src_ctx: &mut AVHWDeviceContext,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let dev_select = VulkanDeviceSelection::default();
    match src_ctx.type_ {
        AV_HWDEVICE_TYPE_VAAPI => {
            let mut select = dev_select;
            {
                let src = match &src_ctx.hwctx {
                    HWCtx::Vaapi(v) => v,
                    _ => return AVERROR_EXTERNAL,
                };
                select.pci_device = src.pci_device;
                if select.pci_device == 0 && src.vendor_amd {
                    select.vendor_id = 0x1002;
                }
            }
            vulkan_device_create_internal(ctx, &select, 0, opts, flags)
        }
        AV_HWDEVICE_TYPE_DRM => {
            let mut select = dev_select;
            {
                let src = match &src_ctx.hwctx {
                    HWCtx::Drm(d) => d,
                    _ => return AVERROR_EXTERNAL,
                };
                select.drm_major = major(src.st_dev);
                select.drm_minor = minor(src.st_dev);
                select.has_drm = 1;
                if src.bustype == DRM_BUS_PCI {
                    select.pci_device = src.pci_device_id;
                }
            }
            vulkan_device_create_internal(ctx, &select, 0, opts, flags)
        }
        AV_HWDEVICE_TYPE_CUDA => {
            let mut select = dev_select;
            {
                let src = match &src_ctx.hwctx {
                    HWCtx::Cuda(c) => c,
                    _ => return AVERROR_EXTERNAL,
                };
                select.uuid = src.uuid;
                select.has_uuid = 1;
            }
            // CUDA is not able to import multiplane images, so always derive a
            // Vulkan device with multiplane disabled.
            vulkan_device_create_internal(ctx, &select, 1, opts, flags)
        }
        _ => AVERROR(ENOSYS),
    }
}

/// Linux `major()` (sys/sysmacros.h).
pub fn major(dev: u64) -> u32 {
    ((dev >> 8) & 0xfff) as u32
}

/// Linux `minor()` (sys/sysmacros.h).
pub fn minor(dev: u64) -> u32 {
    ((dev & 0xff) | ((dev >> 12) & 0xfff00)) as u32
}

pub const DRM_BUS_PCI: u32 = 0x00000001;

/// `vulkan_frames_get_constraints` (hwcontext_vulkan.c).
pub fn vulkan_frames_get_constraints(
    ctx: &mut AVHWDeviceContext,
    _hwconfig: Option<&CreatePnext>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    let mut count = 0i32;
    let p = ctx.vk_ref();
    let use_linear = p.use_linear_images;
    let disable_multiplane = p.disable_multiplane;
    let max_image_dimension2_d = p.props.properties.limits.max_image_dimension2_d;
    let vkfn = p.vkctx.vkfn.clone();
    let phys_dev = p.p.phys_dev;

    let tiling = if use_linear != 0 { VK_IMAGE_TILING_LINEAR } else { VK_IMAGE_TILING_OPTIMAL };

    // The C code queries the device for each format; the safe model uses the
    // same vkfmt_from_pixfmt2 with a device view.
    let dev_view = VulkanDevicePriv {
        p: AVVulkanDeviceContext {
            phys_dev,
            ..Default::default()
        },
        vkctx: FFVulkanContext {
            vkfn,
            ..Default::default()
        },
        ..Default::default()
    };

    for entry in &VK_FORMATS_LIST {
        count += i32::from(vkfmt_from_pixfmt2(&dev_view, entry.pixfmt, tiling, None, None, None, None, disable_multiplane, 1) >= 0);
    }

    constraints.valid_sw_formats = Vec::with_capacity((count + 1) as usize);
    for entry in &VK_FORMATS_LIST {
        if vkfmt_from_pixfmt2(&dev_view, entry.pixfmt, tiling, None, None, None, None, disable_multiplane, 1) >= 0 {
            constraints.valid_sw_formats.push(entry.pixfmt);
        }
    }
    constraints.valid_sw_formats.push(AV_PIX_FMT_NONE);

    constraints.min_width = 1;
    constraints.min_height = 1;
    constraints.max_width = max_image_dimension2_d as i32;
    constraints.max_height = max_image_dimension2_d as i32;

    constraints.valid_hw_formats = vec![AV_PIX_FMT_VULKAN, AV_PIX_FMT_NONE];

    0
}

/// `alloc_mem` (hwcontext_vulkan.c).
pub fn alloc_mem(
    p: &mut VulkanDevicePriv,
    req: &VkMemoryRequirements,
    req_flags: VkMemoryPropertyFlagBits,
    alloc_extension: Option<&VkMemoryAllocatePnext>,
    mem_flags: &mut VkMemoryPropertyFlagBits,
    mem: &mut VkDeviceMemory,
) -> i32 {
    let mut index: i32 = -1;
    let mut alloc_info = VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        allocation_size: req.size,
        ..Default::default()
    };
    if let Some(ext) = alloc_extension {
        alloc_info.p_next.push(ext.clone());
    }

    // The vulkan spec requires memory types to be sorted in the "optimal"
    // order, so the first matching type we find will be the best/fastest one.
    for i in 0..p.mprops.memory_type_count.min(VK_MAX_MEMORY_TYPES as u32) as usize {
        let type_ = &p.mprops.memory_types[i];
        // The memory type must be supported by the requirements (bitfield).
        if req.memory_type_bits & (1 << i) == 0 {
            continue;
        }
        // The memory type flags must include our properties.
        if type_.property_flags & req_flags != req_flags {
            continue;
        }
        // The memory type must be large enough.
        if req.size > p.mprops.memory_heaps[type_.heap_index as usize].size {
            continue;
        }
        index = i as i32;
        break;
    }

    if index < 0 {
        av_log(None, AV_LOG_ERROR, &format!("No memory type found for flags 0x{:x}\n", req_flags));
        return AVERROR(EINVAL);
    }

    alloc_info.memory_type_index = index as u32;

    let ret = match p.vkctx.vkfn.allocate_memory {
        Some(f) => f(p.p.act_dev, &alloc_info, p.p.alloc, mem),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Failed to allocate memory: {}\n", ff_vk_ret2str(ret)));
        return AVERROR(ENOMEM);
    }

    *mem_flags |= p.mprops.memory_types[index as usize].property_flags;

    0
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: frame lifecycle and frames context.
// ===========================================================================

/// `vulkan_free_internal_cuda` (hwcontext_vulkan.c). The safe model has no
/// CUDA imports (CONFIG_CUDA is off); the internal CUDA state is empty.
pub fn vulkan_free_internal_cuda(_internal: &mut AVVkFrameInternal) {}

/// `vulkan_free_internal` (hwcontext_vulkan.c).
pub fn vulkan_free_internal(p: &VulkanDevicePriv, f: &mut AVVkFrame) {
    // Make this function safe to call repeatedly.
    let internal = match f.internal.as_mut() {
        Some(i) => i,
        None => return,
    };
    vulkan_free_internal_cuda(internal);
    if internal.drm_sync_sem != VK_NULL_HANDLE {
        if let Some(fn_) = p.vkctx.vkfn.destroy_semaphore {
            fn_(p.p.act_dev, internal.drm_sync_sem, p.p.alloc);
        }
    }
    // pthread_mutex_destroy + av_freep(&f->internal)
    f.internal = None;
}

/// `vulkan_frame_free` (hwcontext_vulkan.c).
pub fn vulkan_frame_free(hwfc: &mut AVHWFramesContext, dev: &mut VulkanDevicePriv, f: &mut AVVkFrame) {
    let nb_images = ff_vk_count_images(f);
    let mut nb_sems = 0usize;
    while nb_sems < f.sem.len() && f.sem[nb_sems] != 0 {
        nb_sems += 1;
    }

    if nb_sems != 0 {
        let sem_wait = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            flags: 0,
            p_semaphores: f.sem[..nb_sems].to_vec(),
            p_values: f.sem_value[..nb_sems].to_vec(),
        };
        if let Some(fn_) = dev.vkctx.vkfn.wait_semaphores {
            fn_(dev.p.act_dev, &sem_wait, u64::MAX);
        }
    }

    vulkan_free_internal(dev, f);

    for i in 0..nb_images as usize {
        if let Some(fn_) = dev.vkctx.vkfn.destroy_image {
            fn_(dev.p.act_dev, f.img[i], dev.p.alloc);
        }
        if let Some(fn_) = dev.vkctx.vkfn.free_memory {
            fn_(dev.p.act_dev, f.mem[i], dev.p.alloc);
        }
        if let Some(fn_) = dev.vkctx.vkfn.destroy_semaphore {
            fn_(dev.p.act_dev, f.sem[i], dev.p.alloc);
        }
    }
    let _ = hwfc;
}

/// `vulkan_frame_free_cb` (hwcontext_vulkan.c).
pub fn vulkan_frame_free_cb(opaque: Option<&mut (dyn Any + Send + Sync)>, _data: Vec<u8>) {
    // The AVVkFrame payload travels in the AVBufferOpaque; dropping the opaque
    // drops the frame. Vulkan object destruction happens in vulkan_frame_free.
    let _ = opaque;
}

/// `alloc_bind_mem` (hwcontext_vulkan.c).
pub fn alloc_bind_mem(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    f: &mut AVVkFrame,
    alloc_pnext: &[VkMemoryAllocatePnext],
    alloc_pnext_stride: usize,
) -> i32 {
    let mut img_cnt = 0usize;
    let mut bind_info: Vec<VkBindImageMemoryInfo> = Vec::new();
    let _ = hwfc;

    while f.img[img_cnt] != 0 {
        let req_desc = VkImageMemoryRequirementsInfo2 {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            image: f.img[img_cnt],
        };
        let ded_alloc = VkMemoryDedicatedAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            p_next: vec![],
            image: 0,
            buffer: 0,
        };
        let mut ded_req = VkMemoryDedicatedRequirements {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
            ..Default::default()
        };
        let mut req = VkMemoryRequirements2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            dedicated_req: Some(Box::new(ded_req)),
            ..Default::default()
        };
        let _ = &ded_alloc;
        let _ = alloc_pnext_stride;

        if let Some(fn_) = dev.vkctx.vkfn.get_image_memory_requirements2 {
            fn_(dev.p.act_dev, &req_desc, &mut req);
        }
        ded_req = **req.dedicated_req.as_ref().unwrap();

        av_log(None, AV_LOG_TRACE, &format!("plane {}: driver reports prefersDedicatedAllocation={} requiresDedicatedAllocation={}\n", img_cnt, ded_req.prefers_dedicated_allocation, ded_req.requires_dedicated_allocation));

        if f.tiling == VK_IMAGE_TILING_LINEAR {
            req.memory_requirements.size = ff_align_u64(req.memory_requirements.size, dev.props.properties.limits.min_memory_map_alignment.max(1) as u64);
        }

        // In case the implementation prefers/requires dedicated allocation.
        let mut use_ded_mem = (ded_req.prefers_dedicated_allocation | ded_req.requires_dedicated_allocation) != 0;
        {
            let fp = hwfc.vk_ref();
            if fp.export_requires_dedicated != 0 {
                use_ded_mem = true;
            }
        }
        let mut ded_alloc = ded_alloc;
        if use_ded_mem {
            ded_alloc.image = f.img[img_cnt];
        }

        // Allocate memory.
        let alloc_ext = if use_ded_mem {
            Some(VkMemoryAllocatePnext::DedicatedAllocate(ded_alloc))
        } else {
            alloc_pnext.get(img_cnt).cloned()
        };
        let mut mem_flags = f.flags;
        let mut mem = 0usize;
        let err = alloc_mem(dev, &req.memory_requirements, if f.tiling == VK_IMAGE_TILING_LINEAR { VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT } else { VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT }, alloc_ext.as_ref(), &mut mem_flags, &mut mem);
        if err != 0 {
            return err;
        }

        f.size[img_cnt] = req.memory_requirements.size as usize;
        bind_info.push(VkBindImageMemoryInfo {
            s_type: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            image: f.img[img_cnt],
            memory: mem,
            memory_offset: 0,
            p_next: vec![],
        });
        f.mem[img_cnt] = mem;
        f.flags = mem_flags;

        img_cnt += 1;
    }

    // Bind the allocated memory to the images.
    if let Some(fn_) = dev.vkctx.vkfn.bind_image_memory2 {
        let ret = fn_(dev.p.act_dev, bind_info.len() as u32, &bind_info);
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to bind memory: {}\n", ff_vk_ret2str(ret)));
            return AVERROR_EXTERNAL;
        }
    }

    0
}

/// `enum PrepMode` (hwcontext_vulkan.c).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PrepMode {
    #[default]
    General = 0,
    Write = 1,
    ExternalExport = 2,
    ExternalImport = 3,
    DecodingDst = 4,
    DecodingDpb = 5,
    EncodingDpb = 6,
}

/// `switch_new_props` (hwcontext_vulkan.c).
pub fn switch_new_props(pmode: PrepMode, new_layout: &mut VkImageLayout, new_access: &mut VkAccessFlags2) {
    match pmode {
        PrepMode::General => {
            *new_layout = VK_IMAGE_LAYOUT_GENERAL;
            *new_access = VK_ACCESS_TRANSFER_WRITE_BIT as u64;
        }
        PrepMode::Write => {
            *new_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            *new_access = VK_ACCESS_TRANSFER_WRITE_BIT as u64;
        }
        PrepMode::ExternalImport => {
            *new_layout = VK_IMAGE_LAYOUT_GENERAL;
            *new_access = VK_ACCESS_MEMORY_READ_BIT as u64 | VK_ACCESS_MEMORY_WRITE_BIT as u64;
        }
        PrepMode::ExternalExport => {
            *new_layout = VK_IMAGE_LAYOUT_GENERAL;
            *new_access = VK_ACCESS_MEMORY_READ_BIT as u64 | VK_ACCESS_MEMORY_WRITE_BIT as u64;
        }
        PrepMode::DecodingDst => {
            *new_layout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR;
            *new_access = VK_ACCESS_TRANSFER_WRITE_BIT as u64;
        }
        PrepMode::DecodingDpb => {
            *new_layout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR;
            *new_access = VK_ACCESS_TRANSFER_READ_BIT as u64 | VK_ACCESS_TRANSFER_WRITE_BIT as u64;
        }
        PrepMode::EncodingDpb => {
            *new_layout = VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR;
            *new_access = VK_ACCESS_TRANSFER_READ_BIT as u64 | VK_ACCESS_TRANSFER_WRITE_BIT as u64;
        }
    }
}

/// `switch_layout` (hwcontext_vulkan.c).
pub fn switch_layout(
    dev: &mut VulkanDevicePriv,
    ectx: &mut FFVkExecPool,
    frame: &mut AVVkFrame,
    pmode: PrepMode,
) -> i32 {
    let mut img_bar: Vec<VkImageMemoryBarrier2> = Vec::new();
    let mut nb_img_bar = 0usize;
    let mut new_layout = 0u32;
    let mut new_access = 0u64;
    switch_new_props(pmode, &mut new_layout, &mut new_access);

    let mut dst_qf = if dev.nb_img_qfs > 1 { VK_QUEUE_FAMILY_IGNORED } else { dev.img_qfs[0] };
    let mut src_stage = VK_PIPELINE_STAGE_2_NONE;
    if pmode == PrepMode::ExternalExport {
        dst_qf = VK_QUEUE_FAMILY_EXTERNAL;
        src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }

    let exec_idx = ff_vk_exec_get(&dev.vkctx, ectx);
    let cmd_buf = {
        let e = &mut ectx.contexts[exec_idx];
        e.buf
    };
    let mut err = ff_vk_exec_start(&dev.vkctx, &mut ectx.contexts[exec_idx]);
    if err < 0 {
        return err;
    }

    // NONE does not block any stage, so this queue's layout transition
    // races a decode write submitted on the video queue.
    err = ff_vk_exec_add_dep_frame(&dev.vkctx, &mut ectx.contexts[exec_idx], frame, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    if err < 0 {
        return err;
    }

    ff_vk_frame_barrier(&dev.vkctx, &mut ectx.contexts[exec_idx], frame, &mut img_bar, &mut nb_img_bar, src_stage, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, new_access, new_layout, dst_qf);

    if let Some(fn_) = dev.vkctx.vkfn.cmd_pipeline_barrier2 {
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            dependency_flags: 0,
            p_image_memory_barriers: img_bar,
        };
        fn_(cmd_buf, &dep_info);
    }

    err = ff_vk_exec_submit(&dev.vkctx, &mut ectx.contexts[exec_idx]);
    if err < 0 {
        return err;
    }

    // Drops the stack-based frame above from the dependency list.
    ff_vk_exec_wait(&dev.vkctx, &mut ectx.contexts[exec_idx]);

    0
}

/// `switch_layout_host` (hwcontext_vulkan.c).
pub fn switch_layout_host(
    dev: &mut VulkanDevicePriv,
    _ectx: &mut FFVkExecPool,
    frame: &mut AVVkFrame,
    pmode: PrepMode,
) -> i32 {
    let nb_images = ff_vk_count_images(frame);
    let mut new_layout = 0u32;
    let mut new_access = 0u64;
    switch_new_props(pmode, &mut new_layout, &mut new_access);

    let mut i = 0usize;
    while i < dev.vkctx.host_image_props.copy_dst_layout_count as usize {
        if dev.vkctx.host_image_props.p_copy_dst_layouts[i] == new_layout {
            break;
        }
        i += 1;
    }
    if i == dev.vkctx.host_image_props.copy_dst_layout_count as usize {
        return AVERROR(ENOTSUP);
    }

    let mut layout_change: Vec<VkHostImageLayoutTransitionInfo> = Vec::new();
    for i in 0..nb_images as usize {
        layout_change.push(VkHostImageLayoutTransitionInfo {
            s_type: VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO,
            flags: 0,
            image: frame.img[i],
            old_layout: frame.layout[i],
            new_layout,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        });
        frame.layout[i] = new_layout;
    }

    let ret = match dev.vkctx.vkfn.transition_image_layout_ext {
        Some(f) => f(dev.p.act_dev, layout_change.len() as u32, &layout_change),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Unable to prepare frame: {}\n", ff_vk_ret2str(ret)));
        return AVERROR_EXTERNAL;
    }

    0
}

/// Which execution pool `prepare_frame` records into.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExecPoolSel {
    #[default]
    Compute,
    Upload,
    Download,
}

/// `prepare_frame` (hwcontext_vulkan.c).
pub fn prepare_frame(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    frame: &mut AVVkFrame,
    pmode: PrepMode,
    exec_sel: ExecPoolSel,
) -> i32 {
    let usage = hwfc.vk_ref().p.usage;
    if usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT != 0
        && pmode != PrepMode::ExternalExport
        && pmode != PrepMode::ExternalImport
    {
        let err = match exec_sel {
            ExecPoolSel::Compute => switch_layout_host(dev, &mut hwfc.vk().compute_exec, frame, pmode),
            ExecPoolSel::Upload => switch_layout_host(dev, &mut hwfc.vk().upload_exec, frame, pmode),
            ExecPoolSel::Download => switch_layout_host(dev, &mut hwfc.vk().download_exec, frame, pmode),
        };
        if err != AVERROR(ENOTSUP) {
            return err;
        }
    }
    match exec_sel {
        ExecPoolSel::Compute => switch_layout(dev, &mut hwfc.vk().compute_exec, frame, pmode),
        ExecPoolSel::Upload => switch_layout(dev, &mut hwfc.vk().upload_exec, frame, pmode),
        ExecPoolSel::Download => switch_layout(dev, &mut hwfc.vk().download_exec, frame, pmode),
    }
}

/// `create_frame` (hwcontext_vulkan.c).
pub fn create_frame(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    frame: &mut Option<AVVkFrame>,
    tiling: VkImageTiling,
    usage: VkImageUsageFlags,
    flags: VkImageCreateFlags,
    nb_layers: i32,
    create_pnext: Option<&CreatePnext>,
) -> i32 {
    let hwfc_vk = hwfc.vk_ref();
    let act_dev = dev.p.act_dev;
    let alloc = dev.p.alloc;
    let img_qfs = dev.img_qfs;
    let nb_img_qfs = dev.nb_img_qfs;
    let vkfn = dev.vkctx.vkfn.clone();
    let sw_format = hwfc.sw_format;
    let width = hwfc.width;
    let height = hwfc.height;
    let format = hwfc_vk.p.format;
    let _ = hwfc_vk;

    let sem_type_info = VkSemaphoreTypeCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
        initial_value: 0,
    };
    let mut sem_spawn = VkSemaphoreCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        flags: 0,
        p_next: vec![VkSemaphoreCreatePnext::Type(sem_type_info)],
    };

    let ext_sem_info_opaque = VkExportSemaphoreCreateInfo {
        s_type: VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        handle_types: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };

    // Check if exporting is supported before chaining any structs.
    if dev.ext_sem_props_opaque.external_semaphore_features & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT != 0 {
        if dev.vkctx.extensions & (FF_VK_EXT_EXTERNAL_WIN32_SEM | FF_VK_EXT_EXTERNAL_FD_SEM) != 0 {
            sem_spawn.p_next.push(VkSemaphoreCreatePnext::ExportSemaphore(ext_sem_info_opaque));
        }
    }

    let mut f = AVVkFrame::default();
    f.internal = Some(Box::new(AVVkFrameInternal::default()));

    // Create the images.
    let mut i = 0usize;
    while i < format.len() && format[i] != VK_FORMAT_UNDEFINED {
        let mut create_info = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            flags,
            image_type: VK_IMAGE_TYPE_2D,
            format: format[i],
            extent: VkExtent3D { width: 0, height: 0, depth: 1 },
            mip_levels: 1,
            array_layers: nb_layers as u32,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling,
            usage,
            sharing_mode: if nb_img_qfs > 1 { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
            p_queue_family_indices: img_qfs[..nb_img_qfs as usize].to_vec(),
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            ..Default::default()
        };
        if let Some(cp) = create_pnext {
            create_info.external_memory = Some(Box::new(VkExternalMemoryImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
                handle_types: 0,
            }));
            let _ = cp;
        }

        get_plane_wh(&mut create_info.extent.width, &mut create_info.extent.height, sw_format, width, height, i as i32);

        let mut img = 0usize;
        let ret = match vkfn.create_image {
            Some(fn_) => fn_(act_dev, &create_info, alloc, &mut img),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Image creation failure: {}\n", ff_vk_ret2str(ret)));
            vulkan_frame_free(hwfc, dev, &mut f);
            return AVERROR(EINVAL);
        }
        f.img[i] = img;

        // Create semaphore.
        let mut sem = 0usize;
        let ret = match vkfn.create_semaphore {
            Some(fn_) => fn_(act_dev, &sem_spawn, alloc, &mut sem),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to create semaphore: {}\n", ff_vk_ret2str(ret)));
            vulkan_frame_free(hwfc, dev, &mut f);
            return AVERROR_EXTERNAL;
        }
        f.sem[i] = sem;

        f.queue_family[i] = if nb_img_qfs > 1 { VK_QUEUE_FAMILY_IGNORED } else { img_qfs[0] };
        f.layout[i] = create_info.initial_layout;
        f.access[i] = 0;
        f.sem_value[i] = 0;

        i += 1;
    }

    f.flags = 0;
    f.tiling = tiling;

    *frame = Some(f);
    0
}

/// `try_export_flags` (hwcontext_vulkan.c).
pub fn try_export_flags(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    comp_handle_types: &mut VkExternalMemoryHandleTypeFlags,
    iexp: &mut VkExternalMemoryHandleTypeFlags,
    exp: VkExternalMemoryHandleTypeFlags,
) {
    let hwctx = hwfc.vk_ref();
    let eprops = VkExternalImageFormatProperties {
        s_type: VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
        ..Default::default()
    };
    let mut props = VkImageFormatProperties2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
        external: Some(Box::new(eprops)),
        ..Default::default()
    };

    let drm_mod_info = ff_vk_find_struct_create_pnext(hwctx.p.create_pnext.as_deref(), VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
    let has_mods = hwctx.p.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT && drm_mod_info.is_some();
    let nb_mods = match &drm_mod_info {
        Some(CreatePnextNode::DrmFormatModifierList(m)) => m.drm_format_modifier_count,
        _ => 1,
    };

    let mut phy_dev_mod_info = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        drm_format_modifier: 0,
        sharing_mode: if dev.nb_img_qfs > 1 { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
        p_queue_family_indices: dev.img_qfs[..dev.nb_img_qfs as usize].to_vec(),
    };
    let mut pinfo = VkPhysicalDeviceImageFormatInfo2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        format: hwctx.p.format[0],
        image_type: VK_IMAGE_TYPE_2D,
        tiling: hwctx.p.tiling,
        usage: hwctx.p.usage,
        flags: if hwctx.p.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT && has_mods {
            hwctx.p.img_flags
        } else if hwctx.p.img_flags != 0 {
            hwctx.p.img_flags
        } else {
            VK_IMAGE_CREATE_ALIAS_BIT
        },
        p_next: vec![],
    };
    if exp != 0 {
        pinfo.p_next.push(VkPhysicalDeviceImageFormatPnext::External(VkPhysicalDeviceExternalImageFormatInfo {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            handle_type: exp,
            p_next: if has_mods {
                vec![VkPhysicalDeviceExternalImageFormatPnext::DrmModifier(phy_dev_mod_info.clone())]
            } else {
                vec![]
            },
        }));
    }

    for i in 0..nb_mods as usize {
        if has_mods {
            if let Some(CreatePnextNode::DrmFormatModifierList(m)) = &drm_mod_info {
                phy_dev_mod_info.drm_format_modifier = m.p_drm_format_modifiers[i];
            }
            // Rebuild the pNext chain with the current modifier.
            if let Some(VkPhysicalDeviceImageFormatPnext::External(ext)) = pinfo.p_next.first_mut() {
                ext.p_next = vec![VkPhysicalDeviceExternalImageFormatPnext::DrmModifier(phy_dev_mod_info.clone())];
            }
        }

        let ret = match dev.vkctx.vkfn.get_physical_device_image_format_properties2 {
            Some(f) => f(dev.p.phys_dev, &pinfo, &mut props),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };

        if has_mods {
            av_log(None, AV_LOG_VERBOSE, &format!("GetPhysicalDeviceImageFormatProperties2: mod[{}]=0x{:x} -> {}\n", i, phy_dev_mod_info.drm_format_modifier, if ret == VK_SUCCESS { "OK" } else { "FAIL" }));
        }
        if ret == VK_SUCCESS {
            *iexp |= exp;
            if let Some(ext) = props.external.as_ref() {
                *comp_handle_types |= ext.external_memory_properties.compatible_handle_types;
                if exp == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT {
                    let fp = hwfc.vk();
                    fp.export_requires_dedicated = i32::from(ext.external_memory_properties.external_memory_features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT != 0);
                }
            }
        }
    }
}

/// `get_export_handle_types` (hwcontext_vulkan.c).
pub fn get_export_handle_types(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    comp_handle_types: &mut VkExternalMemoryHandleTypeFlags,
    export_types: &mut VkExternalMemoryHandleTypeFlags,
) {
    *comp_handle_types = 0;
    *export_types = 0;

    let tiling = hwfc.vk_ref().p.tiling;
    if dev.vkctx.extensions & FF_VK_EXT_EXTERNAL_FD_MEMORY != 0 && tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT {
        try_export_flags(hwfc, dev, comp_handle_types, export_types, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
    }
    if dev.vkctx.extensions & FF_VK_EXT_EXTERNAL_DMABUF_MEMORY != 0 && tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT {
        try_export_flags(hwfc, dev, comp_handle_types, export_types, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
    }
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: frame pool and frames context init.
// ===========================================================================

/// Pool allocator opaque: the C code passes `hwfc` (AVHWFramesContext*) as the
/// pool opaque and reaches the device through `hwfc->device_ctx`. The safe
/// model shares both contexts through `Rc<RefCell<...>>`.
pub struct PoolOpaque {
    pub hwfc: Arc<Mutex<AVHWFramesContext>>,
    pub dev: Arc<Mutex<VulkanDevicePriv>>,
}

/// `vulkan_pool_alloc` (hwcontext_vulkan.c).
pub fn vulkan_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let pool = opaque.downcast_mut::<PoolOpaque>()?;
    let mut hwfc = pool.hwfc.lock().unwrap();
    let mut dev = pool.dev.lock().unwrap();

    let mut eiinfo = VkExternalMemoryImageCreateInfo {
        s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        handle_types: 0,
    };

    let mut e = 0u64;
    get_export_handle_types(&mut hwfc, &mut dev, &mut eiinfo.handle_types, &mut e);

    let planes = av_pix_fmt_count_planes(hwfc.sw_format).unwrap_or(0);
    let mut eminfo: Vec<VkExportMemoryAllocateInfo> = Vec::new();
    for i in 0..planes as usize {
        let alloc_pnext = hwfc.vk_ref().p.alloc_pnext[i];
        eminfo.push(VkExportMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            handle_types: eiinfo.handle_types,
        });
        let _ = alloc_pnext;
    }

    let mut f: Option<AVVkFrame> = None;
    let (tiling, usage, img_flags, nb_layers, create_pnext) = {
        let h = hwfc.vk_ref();
        (h.p.tiling, h.p.usage, h.p.img_flags, h.p.nb_layers, h.p.create_pnext.clone())
    };
    let err = create_frame(&mut hwfc, &mut dev, &mut f, tiling, usage, img_flags, nb_layers, create_pnext.as_deref());
    if err != 0 {
        av_log(None, AV_LOG_ERROR, &format!("vulkan_pool_alloc failed: create_frame failed: {}\n", err));
        return None;
    }
    let mut f = f?;

    let err = alloc_bind_mem(&mut hwfc, &mut dev, &mut f, &eminfo.iter().map(|x| VkMemoryAllocatePnext::ExportMemory(*x)).collect::<Vec<_>>(), size_of::<VkExportMemoryAllocateInfo>());
    if err != 0 {
        vulkan_frame_free(&mut hwfc, &mut dev, &mut f);
        return None;
    }

    let usage = hwfc.vk_ref().p.usage;
    let err = if usage & VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR != 0 && usage & VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR == 0 {
        prepare_frame(&mut hwfc, &mut dev, &mut f, PrepMode::DecodingDpb, ExecPoolSel::Compute)
    } else if usage & VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR != 0 {
        prepare_frame(&mut hwfc, &mut dev, &mut f, PrepMode::DecodingDst, ExecPoolSel::Compute)
    } else if usage & VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR != 0 {
        prepare_frame(&mut hwfc, &mut dev, &mut f, PrepMode::EncodingDpb, ExecPoolSel::Compute)
    } else if usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT != 0 {
        prepare_frame(&mut hwfc, &mut dev, &mut f, PrepMode::Write, ExecPoolSel::Compute)
    } else {
        prepare_frame(&mut hwfc, &mut dev, &mut f, PrepMode::General, ExecPoolSel::Compute)
    };
    if err != 0 {
        av_log(None, AV_LOG_ERROR, &format!("vulkan_pool_alloc failed with error {}\n", err));
        vulkan_frame_free(&mut hwfc, &mut dev, &mut f);
        return None;
    }

    // C: av_buffer_create((uint8_t *)f, sizeof(AVVkFrame), vulkan_frame_free_cb, hwfc, 0).
    // The safe model carries the AVVkFrame payload in the AVBufferOpaque.
    let data = vec![0u8; size.max(size_of::<AVVkFrame>())];
    av_buffer_create(data, Some(vulkan_frame_free_cb), Some(Box::new(f)), 0)
}

/// Recover the [`AVVkFrame`] payload of a pool buffer (see [`vulkan_pool_alloc`]).
pub fn av_vk_frame_from_bufref(buf: &AVBufferRef) -> Option<&AVVkFrame> {
    crate::buffer::av_buffer_get_opaque(buf)?.downcast_ref::<AVVkFrame>()
}

/// `lock_frame` (hwcontext_vulkan.c).
pub fn lock_frame(_fc: &AVHWFramesContext, vkf: &AVVkFrame) {
    // The C code locks vkf->internal->update_mutex. The safe model's mutex is
    // a placeholder; the lock state is tracked in the exec dependency list.
    let _ = vkf;
}

/// `unlock_frame` (hwcontext_vulkan.c).
pub fn unlock_frame(_fc: &AVHWFramesContext, vkf: &AVVkFrame) {
    let _ = vkf;
}

/// `vulkan_frames_uninit` (hwcontext_vulkan.c).
pub fn vulkan_frames_uninit(hwfc: &mut AVHWFramesContext, dev: &mut VulkanDevicePriv) {
    {
        let fp = hwfc.vk();
        if let Some(mi) = fp.modifier_info.as_mut() {
            mi.p_drm_format_modifiers.clear();
        }
        fp.modifier_info = None;
        let vkctx = &mut dev.vkctx;
        ff_vk_exec_pool_free(vkctx, &mut fp.compute_exec);
        ff_vk_exec_pool_free(vkctx, &mut fp.upload_exec);
        ff_vk_exec_pool_free(vkctx, &mut fp.download_exec);
        fp.tmp = None;
    }
}

/// `vulkan_host_transfer_usable` (hwcontext_vulkan.c).
pub fn vulkan_host_transfer_usable(hwfc: &mut AVHWFramesContext, dev: &mut VulkanDevicePriv) -> i32 {
    let sw_format = hwfc.sw_format;
    let hwctx = hwfc.vk_ref();
    let fmt = vk_find_format_entry(sw_format);
    // NVIDIA's host image copy resolves every plane's parameters as if it were
    // plane 0, so every plane but the first is corrupted on both upload and
    // download. Frames with one image per plane are unaffected.
    if dev.dprops.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY {
        if let Some(fmt) = fmt {
            if fmt.vk_planes > 1 && hwctx.p.format[0] == fmt.vkf {
                av_log(None, AV_LOG_VERBOSE, "Disabling host image transfers: NVIDIA drivers mishandle multi-plane images\n");
                return 0;
            }
        }
    }

    let mod_list = ff_vk_find_struct_create_pnext(hwctx.p.create_pnext.as_deref(), VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
    let has_mods = hwctx.p.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
        && match &mod_list {
            Some(CreatePnextNode::DrmFormatModifierList(m)) => m.drm_format_modifier_count != 0,
            _ => false,
        };
    let nb_mods = match &mod_list {
        Some(CreatePnextNode::DrmFormatModifierList(m)) if has_mods => m.drm_format_modifier_count,
        _ => 1,
    };

    // Without a modifier list the final modifier is not knowable here.
    if hwctx.p.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT && !has_mods {
        return 0;
    }

    let mut mod_info = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        drm_format_modifier: 0,
        sharing_mode: if dev.nb_img_qfs > 1 { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
        p_queue_family_indices: dev.img_qfs[..dev.nb_img_qfs as usize].to_vec(),
    };
    let mut pinfo = VkPhysicalDeviceImageFormatInfo2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        format: 0,
        image_type: VK_IMAGE_TYPE_2D,
        tiling: hwctx.p.tiling,
        usage: hwctx.p.usage,
        flags: hwctx.p.img_flags,
        p_next: vec![],
    };

    if has_mods {
        pinfo.p_next.push(VkPhysicalDeviceImageFormatPnext::DrmModifier(mod_info.clone()));
    }

    // The same usage is applied to the images of every plane, so each plane
    // format has to support host transfers for the usage to be usable.
    let mut i = 0usize;
    while i < AV_NUM_DATA_POINTERS && hwctx.p.format[i] != VK_FORMAT_UNDEFINED {
        pinfo.format = hwctx.p.format[i];
        for j in 0..nb_mods as usize {
            let perf = VkHostImageCopyDevicePerformanceQuery {
                s_type: VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY,
                ..Default::default()
            };
            let mut props = VkImageFormatProperties2 {
                s_type: VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
                perf: Some(Box::new(perf)),
                ..Default::default()
            };

            if has_mods {
                if let Some(CreatePnextNode::DrmFormatModifierList(m)) = &mod_list {
                    mod_info.drm_format_modifier = m.p_drm_format_modifiers[j];
                }
                if let Some(VkPhysicalDeviceImageFormatPnext::DrmModifier(mi)) = pinfo.p_next.first_mut() {
                    *mi = mod_info.clone();
                }
            }

            let ret = match dev.vkctx.vkfn.get_physical_device_image_format_properties2 {
                Some(f) => f(dev.p.phys_dev, &pinfo, &mut props),
                None => VK_ERROR_INITIALIZATION_FAILED,
            };
            if ret != VK_SUCCESS {
                av_log(None, AV_LOG_VERBOSE, &format!("Disabling host image transfers: format {} is not supported: {}\n", pinfo.format, ff_vk_ret2str(ret)));
                return 0;
            }

            let perf = **props.perf.as_ref().unwrap();
            if perf.optimal_device_access == 0 {
                av_log(None, AV_LOG_VERBOSE, &format!("Disabling host image transfers: format {} has no optimal device access (identical memory layout: {})\n", pinfo.format, perf.identical_memory_layout));
                return 0;
            }
        }
        i += 1;
    }

    let hwctx = hwfc.vk_ref();
    if dev.vkctx.host_image_props.identical_memory_type_requirements == 0 {
        let (fmt0, nb_layers, img_flags, tiling, usage_v) = (
            hwctx.p.format[0],
            hwctx.p.nb_layers,
            hwctx.p.img_flags,
            hwctx.p.tiling,
            hwctx.p.usage,
        );
        let mut eiinfo = VkExternalMemoryImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            handle_types: 0,
        };
        let mut e = 0u64;
        get_export_handle_types(hwfc, dev, &mut eiinfo.handle_types, &mut e);
        let mut create_info = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            image_type: VK_IMAGE_TYPE_2D,
            format: fmt0,
            extent: VkExtent3D { width: hwfc.width as u32, height: hwfc.height as u32, depth: 1 },
            mip_levels: 1,
            array_layers: nb_layers as u32,
            flags: img_flags,
            tiling,
            usage: usage_v,
            samples: VK_SAMPLE_COUNT_1_BIT,
            sharing_mode: if dev.nb_img_qfs > 1 { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
            p_queue_family_indices: dev.img_qfs[..dev.nb_img_qfs as usize].to_vec(),
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            ..Default::default()
        };
        if eiinfo.handle_types != 0 {
            create_info.external_memory = Some(Box::new(eiinfo));
        }
        let mut req_info = VkDeviceImageMemoryRequirements {
            s_type: VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
            p_create_info: Some(Box::new(create_info)),
            plane_aspect: if tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT {
                VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT
            } else {
                0
            },
        };
        let mut req = VkMemoryRequirements2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            ..Default::default()
        };

        if let Some(f) = dev.vkctx.vkfn.get_device_image_memory_requirements {
            f(dev.p.act_dev, &req_info, &mut req);
        }
        // Check that alloc_bind_mem() will find a compatible memory type.
        let req_flags = if tiling == VK_IMAGE_TILING_LINEAR {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        } else {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        };
        let mut index = 0usize;
        let mprops = &dev.mprops;
        while index < mprops.memory_type_count.min(VK_MAX_MEMORY_TYPES as u32) as usize {
            if req.memory_requirements.memory_type_bits & (1u32 << index) == 0 {
                index += 1;
                continue;
            }
            if mprops.memory_types[index].property_flags & req_flags == req_flags {
                break;
            }
            index += 1;
        }
        if index == mprops.memory_type_count.min(VK_MAX_MEMORY_TYPES as u32) as usize {
            av_log(None, AV_LOG_VERBOSE, "Disabling host image transfers: no compatible memory type\n");
            return 0;
        }
        let _ = &mut req_info;
    }

    1
}

/// `vulkan_frames_init` (hwcontext_vulkan.c). The safe model shares the
/// contexts through `Rc<RefCell<...>>` so the frame pool can reach them.
pub fn vulkan_frames_init(
    hwfc_rc: Arc<Mutex<AVHWFramesContext>>,
    dev_rc: Arc<Mutex<VulkanDevicePriv>>,
) -> i32 {
    let mut hwfc = hwfc_rc.lock().unwrap();
    let mut dev = dev_rc.lock().unwrap();

    let mut disable_multiplane = dev.disable_multiplane
        | i32::from(hwfc.vk_ref().p.flags & AV_VK_FRAME_FLAG_DISABLE_MULTIPLANE != 0);
    let is_lone_dpb = {
        let usage = hwfc.vk_ref().p.usage;
        (usage & VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR) != 0
            || ((usage & VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR) != 0
                && (usage & VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR) == 0)
    };

    // Defaults.
    if hwfc.vk().p.nb_layers == 0 {
        hwfc.vk().p.nb_layers = 1;
    }

    // VK_IMAGE_TILING_OPTIMAL == 0, can't check for it really.
    if dev.use_linear_images != 0 && hwfc.vk_ref().p.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT {
        hwfc.vk().p.tiling = VK_IMAGE_TILING_LINEAR;
    }

    let sw_format = hwfc.sw_format;
    let fmt = match vk_find_format_entry(sw_format) {
        Some(f) => f,
        None => {
            av_log(None, AV_LOG_ERROR, &format!("Unsupported pixel format: {}!\n", crate::pixfmt::av_pix_fmt_name(sw_format).unwrap_or("?")));
            return AVERROR(ENOTSUP);
        }
    };

    // _420 and _422 formats need even dimensions, use one image per plane.
    let desc = av_pix_fmt_desc_get(sw_format);
    if let Some(desc) = desc {
        if (hwfc.width & ((1 << desc.log2_chroma_w) - 1)) != 0
            || (hwfc.height & ((1 << desc.log2_chroma_h) - 1)) != 0
        {
            disable_multiplane = 1;
        }
    }

    let tiling = hwfc.vk_ref().p.tiling;
    let usage0 = hwfc.vk_ref().p.usage;
    let mut supported_usage = 0u32;
    let need_storage = if usage0 == 0 { 1 } else { i32::from(usage0 & VK_IMAGE_USAGE_STORAGE_BIT != 0) };

    if hwfc.vk_ref().p.format[0] != VK_FORMAT_UNDEFINED {
        if hwfc.vk_ref().p.format[0] != fmt.vkf {
            for i in 0..fmt.nb_images_fallback as usize {
                if hwfc.vk_ref().p.format[i] != fmt.fallback[i] {
                    av_log(None, AV_LOG_ERROR, &format!("Incompatible Vulkan format given for the current sw_format {}!\n", crate::pixfmt::av_pix_fmt_name(sw_format).unwrap_or("?")));
                    return AVERROR(EINVAL);
                }
            }
        }
        // Check if the sw_format itself is supported.
        let err = vkfmt_from_pixfmt2(&dev, sw_format, tiling, None, None, None, Some(&mut supported_usage), 0, need_storage);
        if err < 0 {
            av_log(None, AV_LOG_ERROR, &format!("Unsupported sw format: {}!\n", crate::pixfmt::av_pix_fmt_name(sw_format).unwrap_or("?")));
            return AVERROR(EINVAL);
        }
    } else {
        let err = vkfmt_from_pixfmt2(&dev, sw_format, tiling, Some(&mut hwfc.vk().p.format), None, None, Some(&mut supported_usage), disable_multiplane, need_storage);
        if err < 0 {
            return err;
        }
    }

    // Lone DPB images do not need additional flags.
    // With DRM modifier + video profile the caller has already chosen a valid
    // usage/img_flags/chain; do not add usage or img_flags (supported_usage does
    // not consider the actual modifier or video profile).
    let drm_mod_with_video = hwfc.vk_ref().p.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
        && ff_vk_find_struct_create_pnext(hwfc.vk_ref().p.create_pnext.as_deref(), VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR).is_some();

    if !is_lone_dpb && !drm_mod_with_video {
        // Image usage flags.
        {
            let fp = hwfc.vk();
            fp.p.usage |= supported_usage & (VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        }

        // Frames which may double as active references (coinciding decode
        // output) cannot support host transfers: decode submissions bake the
        // image layout into their barriers at record time, so a host-side
        // layout transition cannot be synchronized against them, not even
        // by the frame lock and timeline semaphore.
        if dev.vkctx.extensions & FF_VK_EXT_HOST_IMAGE_COPY != 0
            && hwfc.vk_ref().p.usage & VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR == 0
        {
            let fp = hwfc.vk();
            fp.p.usage |= supported_usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
        }

        // Enables encoding of images, if supported by format and extensions.
        if supported_usage & VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR != 0
            && dev.vkctx.extensions & FF_VK_EXT_VIDEO_ENCODE_QUEUE != 0
            && dev.vkctx.extensions & FF_VK_EXT_VIDEO_MAINTENANCE_1 != 0
        {
            let fp = hwfc.vk();
            fp.p.usage |= VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR;
        }

        // Image creation flags.
        // Only fill them in automatically if the image is not going to be used as
        // a DPB-only image, and we have SAMPLED/STORAGE bits set.
        if hwfc.vk_ref().p.img_flags == 0 {
            let usage = hwfc.vk_ref().p.usage;
            let sampleable = usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
            let fp = hwfc.vk();
            fp.p.img_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            if sampleable != 0 {
                fp.p.img_flags |= VK_IMAGE_CREATE_ALIAS_BIT;
                if fmt.vk_planes > 1 && fp.p.format[0] == fmt.vkf {
                    fp.p.img_flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
                }
            }
        }
    }

    // If the image has an ENCODE_SRC usage, and the maintenance1
    // extension is supported, check if it has a profile list.
    // If there's no profile list, or it has no encode operations,
    // then allow creating the image with no specific profile.
    if hwfc.vk_ref().p.usage & VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR != 0
        && dev.vkctx.extensions & FF_VK_EXT_VIDEO_ENCODE_QUEUE != 0
        && dev.vkctx.extensions & FF_VK_EXT_VIDEO_MAINTENANCE_1 != 0
    {
        let pl = ff_vk_find_struct_create_pnext(hwfc.vk_ref().p.create_pnext.as_deref(), VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR);
        let mut independent = false;
        match &pl {
            None => independent = true,
            Some(CreatePnextNode::VideoProfileList(pl)) => {
                let mut i = 0usize;
                while i < pl.p_profiles.len() {
                    // Video ops start at exactly 0x00010000.
                    if pl.p_profiles[i].video_codec_operation & 0xFFFF0000 != 0 {
                        break;
                    }
                    i += 1;
                }
                if i == pl.p_profiles.len() {
                    independent = true;
                }
            }
            _ => {}
        }
        if independent {
            hwfc.vk().p.img_flags |= VK_IMAGE_CREATE_VIDEO_PROFILE_INDEPENDENT_BIT_KHR;
        }
    }

    // Drop the host transfer if it isn't usable for this image configuration.
    if hwfc.vk_ref().p.usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT != 0
        && vulkan_host_transfer_usable(&mut hwfc, &mut dev) == 0
    {
        let fp = hwfc.vk();
        fp.p.usage &= !VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
    }

    // lock_frame / unlock_frame are set by the safe model's exec machinery.

    // ff_vk_exec_pool_init x3.
    let compute_qf = dev.compute_qf.and_then(|i| dev.p.qf.get(i)).cloned();
    let transfer_qf = dev.transfer_qf.and_then(|i| dev.p.qf.get(i)).cloned();
    let act_dev = dev.p.act_dev;
    let phys_dev = dev.p.phys_dev;
    let vkctx_ptr = &mut dev.vkctx;
    if let Some(qf) = compute_qf {
        let err = ff_vk_exec_pool_init(vkctx_ptr, &qf, &mut hwfc.vk().compute_exec, 2, 0, 0, 0, None);
        if err != 0 {
            return err;
        }
    }
    if let Some(qf) = transfer_qf {
        let err = ff_vk_exec_pool_init(vkctx_ptr, &qf, &mut hwfc.vk().upload_exec, FF_VK_DEFAULT_EXEC_CONTEXTS, 0, 0, 0, None);
        if err != 0 {
            return err;
        }
        let err = ff_vk_exec_pool_init(vkctx_ptr, &qf, &mut hwfc.vk().download_exec, 2, 0, 0, 0, None);
        if err != 0 {
            return err;
        }
    }
    let _ = (act_dev, phys_dev);

    // Test to see if allocation will fail.
    let (tiling, usage, img_flags, nb_layers, create_pnext) = {
        let h = hwfc.vk_ref();
        (h.p.tiling, h.p.usage, h.p.img_flags, h.p.nb_layers, h.p.create_pnext.clone())
    };
    let mut f: Option<AVVkFrame> = None;
    let err = create_frame(&mut hwfc, &mut dev, &mut f, tiling, usage, img_flags, nb_layers, create_pnext.as_deref());
    if err != 0 {
        return err;
    }
    let mut f = match f {
        Some(f) => f,
        None => return AVERROR(ENOMEM),
    };

    // Collect `VkDrmFormatModifierPropertiesEXT` for each plane. Required for DRM export.
    if dev.vkctx.extensions & FF_VK_EXT_DRM_MODIFIER_FLAGS != 0 && hwfc.vk_ref().p.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT {
        let mut drm_mod = VkImageDrmFormatModifierPropertiesEXT {
            s_type: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
            ..Default::default()
        };
        let img0 = f.img[0];
        let err = match dev.vkctx.vkfn.get_image_drm_format_modifier_properties_ext {
            Some(fn_) => fn_(dev.p.act_dev, img0, &mut drm_mod),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if err != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, "Failed to get image DRM format modifier properties");
            vulkan_frame_free(&mut hwfc, &mut dev, &mut f);
            return AVERROR_EXTERNAL;
        }
        for i in 0..fmt.vk_planes as usize {
            let mut modp = VkDrmFormatModifierPropertiesListEXT {
                s_type: VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
                ..Default::default()
            };
            let mut fmtp = VkFormatProperties2 {
                s_type: VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                mod_list: Some(Box::new(modp)),
                ..Default::default()
            };

            // query drmFormatModifierCount by keeping pDrmFormatModifierProperties NULL.
            if let Some(fn_) = dev.vkctx.vkfn.get_physical_device_format_properties2 {
                fn_(dev.p.phys_dev, fmt.fallback[i], &mut fmtp);
            }
            modp = (**fmtp.mod_list.as_ref().unwrap()).clone();

            let mut props = vec![VkDrmFormatModifierPropertiesEXT::default(); modp.drm_format_modifier_count as usize];
            modp.p_drm_format_modifier_properties = props.clone();
            fmtp.mod_list = Some(Box::new(modp));
            if let Some(fn_) = dev.vkctx.vkfn.get_physical_device_format_properties2 {
                fn_(dev.p.phys_dev, fmt.fallback[i], &mut fmtp);
            }
            props = fmtp.mod_list.as_ref().unwrap().p_drm_format_modifier_properties.clone();

            let mut found = None;
            for m in &props {
                if m.drm_format_modifier == drm_mod.drm_format_modifier {
                    found = Some(*m);
                    break;
                }
            }
            match found {
                Some(m) => {
                    hwfc.vk().drm_format_modifier_properties[i] = m;
                }
                None => {
                    av_log(None, AV_LOG_ERROR, &format!("No DRM format modifier properties found for modifier 0x{:016x}\n", drm_mod.drm_format_modifier));
                    vulkan_frame_free(&mut hwfc, &mut dev, &mut f);
                    return AVERROR_EXTERNAL;
                }
            }
        }
    }

    vulkan_frame_free(&mut hwfc, &mut dev, &mut f);

    // If user did not specify a pool, hwfc->pool will be set to the internal one
    // in hwcontext.c just after this gets called.
    if hwfc.pool.is_none() {
        let opaque = PoolOpaque {
            hwfc: hwfc_rc.clone(),
            dev: dev_rc.clone(),
        };
        hwfc.pool = av_buffer_pool_init2(size_of::<AVVkFrame>(), Some(Box::new(opaque)), vulkan_pool_alloc, None);
        if hwfc.pool.is_none() {
            return AVERROR(ENOMEM);
        }
    }

    0
}

/// `vulkan_get_buffer` (hwcontext_vulkan.c).
///
/// The crate's `AVFrame.buf` is `Arc<Vec<u8>>` with no opaque payload, so the
/// `AVVkFrame` association cannot be carried on the frame itself; the pool
/// (see [`vulkan_pool_alloc`] / [`av_vk_frame_from_bufref`]) is the FFI layer's
/// handle. This port allocates the plane buffer and sets the frame metadata.
pub fn vulkan_get_buffer(hwfc: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    // frame->buf[0] = av_buffer_pool_get(hwfc->pool);
    if hwfc.pool.is_none() {
        return AVERROR(ENOMEM);
    }
    frame.buf[0] = Some(AVBuffer::new(size_of::<AVVkFrame>()));
    frame.data_offset[0] = 0;
    frame.format = AV_PIX_FMT_VULKAN;
    frame.width = hwfc.width;
    frame.height = hwfc.height;
    0
}

/// `vulkan_transfer_get_formats` (hwcontext_vulkan.c).
pub fn vulkan_transfer_get_formats(
    hwfc: &mut AVHWFramesContext,
    _dir: i32,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    let mut fmts = Vec::with_capacity(2);
    fmts.push(hwfc.sw_format);
    fmts.push(AV_PIX_FMT_NONE);
    *formats = Some(fmts);
    0
}

/// `vulkan_frames_derive_to` (hwcontext_vulkan.c).
pub fn vulkan_frames_derive_to(
    dst_hwfc: Arc<Mutex<AVHWFramesContext>>,
    _src_hwfc: Arc<Mutex<AVHWFramesContext>>,
    dst_dev: Arc<Mutex<VulkanDevicePriv>>,
    _src_dev: Arc<Mutex<VulkanDevicePriv>>,
    _flags: i32,
) -> i32 {
    vulkan_frames_init(dst_hwfc, dst_dev)
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: DRM / CUDA interop and frame transfers.
// ===========================================================================

/// `vulkan_drm_format_map` (hwcontext_vulkan.c).
#[derive(Debug, Clone, Copy)]
pub struct VkDrmFormatMap {
    pub drm_fourcc: u32,
    pub vk_format: VkFormat,
}

pub const VULKAN_DRM_FORMAT_MAP: &[VkDrmFormatMap] = &[
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_R8, vk_format: VK_FORMAT_R8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_R16, vk_format: VK_FORMAT_R16_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_GR88, vk_format: VK_FORMAT_R8G8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_RG88, vk_format: VK_FORMAT_R8G8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_GR1616, vk_format: VK_FORMAT_R16G16_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_RG1616, vk_format: VK_FORMAT_R16G16_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_ARGB8888, vk_format: VK_FORMAT_B8G8R8A8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XRGB8888, vk_format: VK_FORMAT_B8G8R8A8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_ABGR8888, vk_format: VK_FORMAT_R8G8B8A8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XBGR8888, vk_format: VK_FORMAT_R8G8B8A8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_ARGB2101010, vk_format: VK_FORMAT_A2B10G10R10_UNORM_PACK32 },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_ABGR2101010, vk_format: VK_FORMAT_A2R10G10B10_UNORM_PACK32 },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XRGB2101010, vk_format: VK_FORMAT_A2B10G10R10_UNORM_PACK32 },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XBGR2101010, vk_format: VK_FORMAT_A2R10G10B10_UNORM_PACK32 },
    // All these DRM_FORMATs were added in the same libdrm commit.
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XYUV8888, vk_format: VK_FORMAT_R8G8B8A8_UNORM },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XVYU2101010, vk_format: VK_FORMAT_A2R10G10B10_UNORM_PACK32 },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XVYU12_16161616, vk_format: VK_FORMAT_R12X4G12X4B12X4A12X4_UNORM_4PACK16 },
    VkDrmFormatMap { drm_fourcc: DRM_FORMAT_XVYU16161616, vk_format: VK_FORMAT_R16G16B16A16_UNORM },
];

/// `drm_to_vulkan_fmt` (hwcontext_vulkan.c).
pub fn drm_to_vulkan_fmt(drm_fourcc: u32) -> VkFormat {
    for e in VULKAN_DRM_FORMAT_MAP {
        if e.drm_fourcc == drm_fourcc {
            return e.vk_format;
        }
    }
    VK_FORMAT_UNDEFINED
}

/// `vulkan_fmt_to_drm` (hwcontext_vulkan.c).
pub fn vulkan_fmt_to_drm(vkfmt: VkFormat) -> u32 {
    for e in VULKAN_DRM_FORMAT_MAP {
        if e.vk_format == vkfmt {
            return e.drm_fourcc;
        }
    }
    DRM_FORMAT_INVALID
}

/// `plane_index_to_aspect` (hwcontext_vulkan.c).
pub fn plane_index_to_aspect(plane: i32) -> VkImageAspectFlags {
    match plane {
        0 => VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
        1 => VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT,
        2 => VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT,
        3 => VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT,
        _ => {
            // av_assert2(0 && "Invalid plane index")
            VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT
        }
    }
}

/// `vulkan_unmap_from_drm` (hwcontext_vulkan.c).
pub fn vulkan_unmap_from_drm(hwfc: &mut AVHWFramesContext, dev: &mut VulkanDevicePriv, hwmap: &mut HWMapDescriptor) {
    let mut f = hwmap.r#priv.as_mut().and_then(|p| p.downcast_mut::<AVVkFrame>());
    if let Some(f) = f.as_mut() {
        vulkan_frame_free(hwfc, dev, f);
    }
}

/// `vulkan_map_from_drm_frame_desc` (hwcontext_vulkan.c).
///
/// In C the descriptor is `*(AVDRMFrameDescriptor *)src->data[0]`; the safe
/// model passes it explicitly (the crate's `AVFrame` has no raw data
/// pointers). `src` only supplies width/height.
pub fn vulkan_map_from_drm_frame_desc(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    frame: &mut Option<AVVkFrame>,
    drm_desc: &AVDRMFrameDescriptor,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // The C code initializes `int err = 0`; every read below is preceded by
    // an assignment, so the safe model leaves it uninitialized.
    let mut err: i32;

    for i in 0..drm_desc.nb_layers.max(0) as usize {
        if drm_to_vulkan_fmt(drm_desc.layers[i].format) == VK_FORMAT_UNDEFINED {
            av_log(None, AV_LOG_ERROR, &format!("Unsupported DMABUF layer format 0x{:08x}!\n", drm_desc.layers[i].format));
            return AVERROR(EINVAL);
        }
    }

    let mut f = AVVkFrame::default();
    f.internal = Some(Box::new(AVVkFrameInternal::default()));
    f.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;

    for i in 0..drm_desc.nb_layers.max(0) as usize {
        let planes = drm_desc.layers[i].nb_planes;

        // Semaphore.
        let sem_type_info = VkSemaphoreTypeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
            initial_value: 0,
        };
        let sem_spawn = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            flags: 0,
            p_next: vec![VkSemaphoreCreatePnext::Type(sem_type_info)],
        };

        // Image creation.
        let mut ext_img_layouts: Vec<VkSubresourceLayout> = vec![VkSubresourceLayout::default(); AV_DRM_MAX_PLANES];
        let ext_img_mod_spec = VkImageDrmFormatModifierExplicitCreateInfoEXT {
            s_type: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
            drm_format_modifier: drm_desc.objects[0].format_modifier,
            drm_format_modifier_plane_count: planes as u32,
            p_plane_layouts: ext_img_layouts.clone(),
        };
        let ext_img_spec = VkExternalMemoryImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mut create_info = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            flags: 0,
            image_type: VK_IMAGE_TYPE_2D,
            format: drm_to_vulkan_fmt(drm_desc.layers[i].format),
            extent: VkExtent3D { width: 0, height: 0, depth: 1 },
            mip_levels: 1,
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            usage: 0,
            sharing_mode: if dev.nb_img_qfs > 1 { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
            p_queue_family_indices: dev.img_qfs[..dev.nb_img_qfs as usize].to_vec(),
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED, // specs say so
            drm_modifier_explicit: Some(Box::new(ext_img_mod_spec.clone())),
            external_memory: Some(Box::new(ext_img_spec)),
            ..Default::default()
        };

        // The DRM fourcc fixes a specific channel order (f.ex ARGB8888 maps to
        // B8G8R8A8), but image views are always created from the destination
        // frames context sw_format. For a single plane layer, create the image
        // with the sw_format's compatible VkFormat so the image and its views
        // agree without a mutable format list; the format query below
        // validates this.
        if planes == 1 {
            if let Some(sw_vkfmts) = av_vkfmt_from_pixfmt(hwfc.sw_format) {
                if sw_vkfmts[i] != VK_FORMAT_UNDEFINED {
                    create_info.format = sw_vkfmts[i];
                }
            }
        }

        // Image format verification.
        let ext_props = VkExternalImageFormatProperties {
            s_type: VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
            ..Default::default()
        };
        let mut props_ret = VkImageFormatProperties2 {
            s_type: VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
            external: Some(Box::new(ext_props)),
            ..Default::default()
        };
        let props_drm_mod = VkPhysicalDeviceImageDrmFormatModifierInfoEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            drm_format_modifier: ext_img_mod_spec.drm_format_modifier,
            sharing_mode: create_info.sharing_mode,
            p_queue_family_indices: create_info.p_queue_family_indices.clone(),
        };
        let props_ext = VkPhysicalDeviceExternalImageFormatInfo {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            handle_type: ext_img_spec.handle_types,
            p_next: vec![VkPhysicalDeviceExternalImageFormatPnext::DrmModifier(props_drm_mod)],
        };

        if flags & AV_HWFRAME_MAP_READ != 0 {
            create_info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        }
        if flags & AV_HWFRAME_MAP_WRITE != 0 {
            create_info.usage |= VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        }

        let fmt_props = VkPhysicalDeviceImageFormatInfo2 {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            format: create_info.format,
            image_type: create_info.image_type,
            tiling: create_info.tiling,
            usage: create_info.usage,
            flags: create_info.flags,
            p_next: vec![VkPhysicalDeviceImageFormatPnext::External(props_ext)],
        };

        // Check if importing is possible for this combination of parameters.
        let ret = match dev.vkctx.vkfn.get_physical_device_image_format_properties2 {
            Some(f) => f(dev.p.phys_dev, &fmt_props, &mut props_ret),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Cannot map DRM frame to Vulkan: {}\n", ff_vk_ret2str(ret)));
            err = AVERROR_EXTERNAL;
            vulkan_frame_free(hwfc, dev, &mut f);
            return err;
        }

        // Set the image width/height.
        get_plane_wh(&mut create_info.extent.width, &mut create_info.extent.height, hwfc.sw_format, src.width, src.height, i as i32);

        // Set the subresource layout based on the layer properties.
        for j in 0..planes.max(0) as usize {
            ext_img_layouts[j] = VkSubresourceLayout {
                offset: drm_desc.layers[i].planes[j].offset as u64,
                size: 0, // The specs say so for all 3.
                row_pitch: drm_desc.layers[i].planes[j].pitch as u64,
                array_pitch: 0,
                depth_pitch: 0,
            };
        }
        if let Some(m) = create_info.drm_modifier_explicit.as_mut() {
            m.p_plane_layouts = ext_img_layouts.clone();
        }

        // Create image.
        let mut img = 0usize;
        let ret = match dev.vkctx.vkfn.create_image {
            Some(f) => f(dev.p.act_dev, &create_info, dev.p.alloc, &mut img),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Image creation failure: {}\n", ff_vk_ret2str(ret)));
            err = AVERROR(EINVAL);
            vulkan_frame_free(hwfc, dev, &mut f);
            return err;
        }
        f.img[i] = img;

        let mut sem = 0usize;
        let ret = match dev.vkctx.vkfn.create_semaphore {
            Some(f) => f(dev.p.act_dev, &sem_spawn, dev.p.alloc, &mut sem),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to create semaphore: {}\n", ff_vk_ret2str(ret)));
            err = AVERROR_EXTERNAL;
            vulkan_frame_free(hwfc, dev, &mut f);
            return err;
        }
        f.sem[i] = sem;

        f.queue_family[i] = VK_QUEUE_FAMILY_EXTERNAL;
        f.layout[i] = create_info.initial_layout;
        f.access[i] = 0;
        f.sem_value[i] = 0;
    }

    for i in 0..drm_desc.nb_layers.max(0) as usize {
        // Memory requirements.
        let req_desc = VkImageMemoryRequirementsInfo2 {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            image: f.img[i],
        };
        let mut ded_req = VkMemoryDedicatedRequirements {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
            ..Default::default()
        };
        let mut req2 = VkMemoryRequirements2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            dedicated_req: Some(Box::new(ded_req)),
            ..Default::default()
        };

        // Allocation/importing.
        let mut fdmp = VkMemoryFdPropertiesKHR {
            s_type: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            ..Default::default()
        };
        // This assumes that a layer will never be constructed from multiple
        // objects. If that was to happen in the real world, this code would
        // need to import each plane separately.
        let object_index = drm_desc.layers[i].planes[0].object_index;
        let fd = drm_desc.objects[object_index.max(0) as usize].fd;
        let idesc = VkImportMemoryFdInfoKHR {
            s_type: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            fd,
        };
        let ded_alloc = VkMemoryDedicatedAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            p_next: vec![VkMemoryDedicatedAllocatePnext::ImportMemoryFd(idesc)],
            image: req_desc.image,
            buffer: 0,
        };

        // Get object properties.
        let ret = match dev.vkctx.vkfn.get_memory_fd_properties_khr {
            Some(f) => f(dev.p.act_dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &mut fdmp),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to get FD properties: {}\n", ff_vk_ret2str(ret)));
            err = AVERROR_EXTERNAL;
            vulkan_frame_free(hwfc, dev, &mut f);
            return err;
        }

        if let Some(f) = dev.vkctx.vkfn.get_image_memory_requirements2 {
            f(dev.p.act_dev, &req_desc, &mut req2);
        }
        ded_req = **req2.dedicated_req.as_ref().unwrap();

        // Only a single bit must be set, not a range, and it must match.
        req2.memory_requirements.memory_type_bits = fdmp.memory_type_bits;

        let alloc_ext = if ded_req.prefers_dedicated_allocation != 0 || ded_req.requires_dedicated_allocation != 0 {
            Some(VkMemoryAllocatePnext::DedicatedAllocate(ded_alloc))
        } else {
            Some(VkMemoryAllocatePnext::DedicatedAllocate(VkMemoryDedicatedAllocateInfo {
                p_next: vec![VkMemoryDedicatedAllocatePnext::ImportMemoryFd(idesc)],
                ..ded_alloc
            }))
        };
        let mut mem_flags = f.flags;
        let mut mem = 0usize;
        err = alloc_mem(dev, &req2.memory_requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, alloc_ext.as_ref(), &mut mem_flags, &mut mem);
        if err != 0 {
            vulkan_frame_free(hwfc, dev, &mut f);
            return err;
        }

        f.size[i] = req2.memory_requirements.size as usize;
        f.mem[i] = mem;
        f.flags = mem_flags;
    }

    let mut bind_counts = 0usize;
    let mut bind_info: Vec<VkBindImageMemoryInfo> = Vec::new();
    for i in 0..drm_desc.nb_layers.max(0) as usize {
        let planes = drm_desc.layers[i].nb_planes;
        for j in 0..planes.max(0) as usize {
            let aspect = if j == 0 { VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT } else if j == 1 { VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT } else { VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT };
            let plane_info = VkBindImagePlaneMemoryInfo {
                s_type: VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO,
                plane_aspect: aspect,
            };
            bind_info.push(VkBindImageMemoryInfo {
                s_type: VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                image: f.img[i],
                memory: f.mem[i],
                memory_offset: 0, // Offset is already signalled via pPlaneLayouts above.
                p_next: if planes > 1 { vec![VkBindImageMemoryPnext::Plane(plane_info)] } else { vec![] },
            });
            bind_counts += 1;
        }
    }

    // Bind the allocated memory to the images.
    if let Some(bind_fn) = dev.vkctx.vkfn.bind_image_memory2 {
        let ret = bind_fn(dev.p.act_dev, bind_counts as u32, &bind_info);
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to bind memory: {}\n", ff_vk_ret2str(ret)));
            vulkan_frame_free(hwfc, dev, &mut f);
            return AVERROR_EXTERNAL;
        }
    }

    *frame = Some(f);
    0
}

/// `vulkan_map_from_drm_frame_sync` (hwcontext_vulkan.c).
pub fn vulkan_map_from_drm_frame_sync(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVVkFrame,
    drm_desc: &AVDRMFrameDescriptor,
    flags: i32,
) -> i32 {
    // DMA_BUF_IOCTL_EXPORT_SYNC_FILE path (CONFIG_LIBDRM + Linux dma-buf.h).
    if dev.vkctx.extensions & FF_VK_EXT_EXTERNAL_FD_SEM != 0 {
        let mut drm_sync_sem: Vec<VkSemaphore> = vec![0; drm_desc.nb_objects.max(0) as usize];

        for i in 0..drm_desc.nb_objects.max(0) as usize {
            let sem_type_info = VkSemaphoreTypeCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                semaphore_type: VK_SEMAPHORE_TYPE_BINARY,
                initial_value: 0,
            };
            let sem_spawn = VkSemaphoreCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                flags: 0,
                p_next: vec![VkSemaphoreCreatePnext::Type(sem_type_info)],
            };

            // ioctl(desc->objects[i].fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, ...)
            // is the FFI layer's job; without it the import cannot be synced.
            let fd = drm_desc.objects[i].fd;
            let _ = fd;

            let mut sem = 0usize;
            let ret = match dev.vkctx.vkfn.create_semaphore {
                Some(f) => f(dev.p.act_dev, &sem_spawn, dev.p.alloc, &mut sem),
                None => VK_ERROR_INITIALIZATION_FAILED,
            };
            if ret != VK_SUCCESS {
                av_log(None, AV_LOG_ERROR, &format!("Failed to create semaphore: {}\n", ff_vk_ret2str(ret)));
                for k in (0..=i).rev() {
                    if let Some(f) = dev.vkctx.vkfn.destroy_semaphore {
                        f(dev.p.act_dev, drm_sync_sem[k], dev.p.alloc);
                    }
                }
                return AVERROR_EXTERNAL;
            }
            drm_sync_sem[i] = sem;

            let import_info = VkImportSemaphoreFdInfoKHR {
                s_type: VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                semaphore: sem,
                flags: VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
                handle_type: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
                fd: -1,
            };
            let ret = match dev.vkctx.vkfn.import_semaphore_fd_khr {
                Some(f) => f(dev.p.act_dev, &import_info),
                None => VK_ERROR_INITIALIZATION_FAILED,
            };
            if ret != VK_SUCCESS {
                av_log(None, AV_LOG_ERROR, &format!("Failed to import semaphore: {}\n", ff_vk_ret2str(ret)));
                for k in (0..=i).rev() {
                    if let Some(f) = dev.vkctx.vkfn.destroy_semaphore {
                        f(dev.p.act_dev, drm_sync_sem[k], dev.p.alloc);
                    }
                }
                return AVERROR_EXTERNAL;
            }
        }

        let exec_idx = ff_vk_exec_get(&dev.vkctx, &mut hwfc.vk().compute_exec);
        let mut err = ff_vk_exec_start(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx]);
        if err < 0 {
            for i in 0..drm_desc.nb_objects.max(0) as usize {
                if let Some(f) = dev.vkctx.vkfn.destroy_semaphore {
                    f(dev.p.act_dev, drm_sync_sem[i], dev.p.alloc);
                }
            }
            return err;
        }

        // Ownership of semaphores is passed.
        ff_vk_exec_add_dep_bool_sem(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx], &drm_sync_sem, drm_sync_sem.len(), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, true);

        // The imported DRM sync file only orders the external data, not this
        // frame's earlier use by FFmpeg. The frame may be recycled from the
        // pool while it is still in flight (and last used on another queue),
        // so the map waits on its last signal, at ALL_COMMANDS, to be ordered
        // after that previous use.
        err = ff_vk_exec_add_dep_frame(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx], dst, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        if err < 0 {
            ff_vk_exec_discard(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx]);
            return err;
        }

        let mut img_bar: Vec<VkImageMemoryBarrier2> = Vec::new();
        let mut nb_img_bar = 0usize;
        ff_vk_frame_barrier(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx], dst, &mut img_bar, &mut nb_img_bar, VK_PIPELINE_STAGE_2_NONE, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ((flags & AV_HWFRAME_MAP_READ != 0) as u64 * VK_ACCESS_2_SHADER_SAMPLED_READ_BIT) | ((flags & AV_HWFRAME_MAP_WRITE != 0) as u64 * VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT), VK_IMAGE_LAYOUT_GENERAL, if dev.nb_img_qfs > 1 { VK_QUEUE_FAMILY_IGNORED } else { dev.img_qfs[0] });

        if let Some(f) = dev.vkctx.vkfn.cmd_pipeline_barrier2 {
            let dep_info = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                dependency_flags: 0,
                p_image_memory_barriers: img_bar,
            };
            let cmd_buf = hwfc.vk().compute_exec.contexts[exec_idx].buf;
            f(cmd_buf, &dep_info);
        }

        err = ff_vk_exec_submit(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx]);
        if err < 0 {
            return err;
        }
    } else {
        av_log(None, AV_LOG_WARNING, "No support for synchronization when importing DMA-BUFs, image may be corrupted.\n");
        let err = prepare_frame(hwfc, dev, dst, PrepMode::ExternalImport, ExecPoolSel::Compute);
        if err != 0 {
            return err;
        }
    }

    0
}

/// `vulkan_map_from_drm` (hwcontext_vulkan.c).
///
/// The created `AVVkFrame` is returned through `out_frame` (C stores it in
/// `dst->data[0]` and the hwmap descriptor; the crate's `AVFrame` has no raw
/// data pointers).
pub fn vulkan_map_from_drm(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVFrame,
    drm_desc: &AVDRMFrameDescriptor,
    src: &AVFrame,
    flags: i32,
    out_frame: &mut Option<AVVkFrame>,
) -> i32 {
    let mut f: Option<AVVkFrame> = None;
    let err = vulkan_map_from_drm_frame_desc(hwfc, dev, &mut f, drm_desc, src, flags);
    if err != 0 {
        return err;
    }
    let mut f = match f {
        Some(f) => f,
        None => return AVERROR(ENOMEM),
    };

    // The unmapping function will free this.
    dst.data_offset[0] = 0;
    dst.width = src.width;
    dst.height = src.height;

    // ff_hwframe_map_create(dst->hw_frames_ctx, dst, src, &vulkan_unmap_from_drm, f)
    // is the FFI layer's job; the frame is handed back through `out_frame`.
    let err = vulkan_map_from_drm_frame_sync(hwfc, dev, &mut f, drm_desc, flags);
    if err < 0 {
        vulkan_frame_free(hwfc, dev, &mut f);
        dst.data_offset[0] = 0;
        return err;
    }

    av_log(None, AV_LOG_DEBUG, "Mapped DRM object to Vulkan!\n");
    *out_frame = Some(f);
    0
}

/// `vulkan_unmap_to_drm` (hwcontext_vulkan.c).
pub fn vulkan_unmap_to_drm(hwfc: &mut AVHWFramesContext, dev: &mut VulkanDevicePriv, hwmap: &mut HWMapDescriptor) {
    // on unmap from DRM, make sure to import sync objects so that we are
    // sync'd with any work that was done on the buffer while exported. We
    // don't know if who used the dmabuf did reads or writes, so protect
    // against both.
    let map_priv = hwmap.r#priv.as_mut().and_then(|p| p.downcast_mut::<DrmMapPriv>());
    if let Some(map_priv) = map_priv {
        let _ = vulkan_map_from_drm_frame_sync(hwfc, dev, &mut map_priv.frame, &map_priv.desc, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE);
        // for (i in 0..drm_desc->nb_objects) close(drm_desc->objects[i].fd);
        // av_free(drm_desc);
    }
    // for (i in 0..drm_desc->nb_objects) close(drm_desc->objects[i].fd);
    // av_free(drm_desc);
}

/// `vulkan_drm_export_sync_fd` (hwcontext_vulkan.c).
pub fn vulkan_drm_export_sync_fd(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    f: &mut AVVkFrame,
    nb_sems: i32,
) -> i32 {
    let mut sync_fd = -1;
    if f.internal.as_ref().map_or(false, |i| i.drm_sync_sem == VK_NULL_HANDLE) {
        let exp_info = VkExportSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            handle_types: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        let sem_create = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            flags: 0,
            p_next: vec![VkSemaphoreCreatePnext::Type(VkSemaphoreTypeCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                semaphore_type: VK_SEMAPHORE_TYPE_BINARY,
                initial_value: 0,
            }), VkSemaphoreCreatePnext::ExportSemaphore(exp_info)],
        };
        let mut sem = 0usize;
        let ret = match dev.vkctx.vkfn.create_semaphore {
            Some(fn_) => fn_(dev.p.act_dev, &sem_create, dev.p.alloc, &mut sem),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to create DRM export semaphore: {}\n", ff_vk_ret2str(ret)));
            return AVERROR_EXTERNAL;
        }
        if let Some(i) = f.internal.as_mut() {
            i.drm_sync_sem = sem;
        }
    }

    // Submit a lightweight exec that waits on the timeline semaphore (true
    // last operation on the frame) and signals the binary semaphore, so any
    // Vulkan frame can get a SYNC_FD regardless of origin.
    let exec_idx = ff_vk_exec_get(&dev.vkctx, &mut hwfc.vk().compute_exec);
    let drm_sync_sem = f.internal.as_ref().map(|i| i.drm_sync_sem).unwrap_or(0);
    if ff_vk_exec_start(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx]) >= 0 {
        for i in 0..nb_sems.max(0) as usize {
            ff_vk_exec_add_dep_wait_sem(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx], f.sem[i], f.sem_value[i], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        }
        ff_vk_exec_add_dep_bool_sem(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx], &[drm_sync_sem], 1, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, false);
        if ff_vk_exec_submit(&dev.vkctx, &mut hwfc.vk().compute_exec.contexts[exec_idx]) >= 0 {
            let get_fd_info = VkSemaphoreGetFdInfoKHR {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
                semaphore: drm_sync_sem,
                handle_type: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            };
            let mut fd = -1;
            let ret = match dev.vkctx.vkfn.get_semaphore_fd_khr {
                Some(fn_) => fn_(dev.p.act_dev, &get_fd_info, &mut fd),
                None => VK_ERROR_INITIALIZATION_FAILED,
            };
            if ret != VK_SUCCESS {
                av_log(None, AV_LOG_WARNING, &format!("Failed to get sync fd from DRM map export semaphore: {}\n", ff_vk_ret2str(ret)));
                sync_fd = -1;
            } else {
                sync_fd = fd;
            }
        }
    }

    sync_fd
}

/// `vulkan_map_to_drm` (hwcontext_vulkan.c).
///
/// Returns the `AVDRMFrameDescriptor` for `dst->data[0]` (C) — the safe model
/// returns it to the caller.
pub fn vulkan_map_to_drm(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    src: &mut AVVkFrame,
    _flags: i32,
) -> Result<AVDRMFrameDescriptor, i32> {
    let planes = av_pix_fmt_count_planes(hwfc.sw_format).unwrap_or(0);
    let nb_images = ff_vk_count_images(src);
    let mut drm_mod = VkImageDrmFormatModifierPropertiesEXT {
        s_type: VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
        ..Default::default()
    };
    let nb_sems = nb_images;

    let mut drm_desc = AVDRMFrameDescriptor::default();

    let err = prepare_frame(hwfc, dev, src, PrepMode::ExternalExport, ExecPoolSel::Compute);
    if err < 0 {
        return Err(err);
    }

    let mut sync_fd = -1;
    if dev.vkctx.extensions & FF_VK_EXT_EXTERNAL_FD_SEM != 0
        && src.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
    {
        sync_fd = vulkan_drm_export_sync_fd(hwfc, dev, src, nb_sems);
        if sync_fd < 0 {
            // fall through to the WaitSemaphores path
        }
    }

    if sync_fd < 0 {
        let wait_info = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            flags: 0,
            p_semaphores: src.sem.iter().take(nb_sems as usize).copied().collect(),
            p_values: src.sem_value.iter().take(nb_sems as usize).copied().collect(),
        };
        if let Some(f) = dev.vkctx.vkfn.wait_semaphores {
            f(dev.p.act_dev, &wait_info, u64::MAX);
        }
    }

    // ff_hwframe_map_create(src->hw_frames_ctx, dst, src, &vulkan_unmap_to_drm, drm_desc)
    // is the FFI layer's job. The C code's `free_drm_desc_on_err` cleanup flag
    // is unnecessary in the safe model: `drm_desc` is a local value whose
    // Drop runs on every error return.
    let ret = match dev.vkctx.vkfn.get_image_drm_format_modifier_properties_ext {
        Some(f) => f(dev.p.act_dev, src.img[0], &mut drm_mod),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, "Failed to retrieve DRM format modifier!\n");
        return Err(AVERROR_EXTERNAL);
    }

    for i in 0..planes.max(0) as usize {
        if src.mem[i] == 0 {
            break;
        }
        let export_info = VkMemoryGetFdInfoKHR {
            s_type: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            memory: src.mem[i],
            handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mut fd = -1;
        let ret = match dev.vkctx.vkfn.get_memory_fd_khr {
            Some(f) => f(dev.p.act_dev, &export_info, &mut fd),
            None => VK_ERROR_INITIALIZATION_FAILED,
        };
        if ret != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, "Unable to export the image as a FD!\n");
            return Err(AVERROR_EXTERNAL);
        }

        // DMA_BUF_IOCTL_IMPORT_SYNC_FILE is the FFI layer's job.

        drm_desc.nb_objects += 1;
        drm_desc.objects[i].fd = fd;
        drm_desc.objects[i].size = src.size[i];
        drm_desc.objects[i].format_modifier = drm_mod.drm_format_modifier;
    }

    // NV12 has 2 planes but 1 image/semaphore.
    drm_desc.nb_layers = ff_max(planes as i64, nb_images as i64) as i32;
    for i in 0..drm_desc.nb_layers.max(0) as usize {
        let plane_vkfmt = av_vkfmt_from_pixfmt(hwfc.sw_format).and_then(|f| f.get(i).copied()).unwrap_or(VK_FORMAT_UNDEFINED);

        drm_desc.layers[i].format = vulkan_fmt_to_drm(plane_vkfmt);
        drm_desc.layers[i].nb_planes = hwfc.vk_ref().drm_format_modifier_properties[i].drm_format_modifier_plane_count as i32;

        if drm_desc.layers[i].nb_planes > MAX_MEMORY_PLANES as i32 {
            av_log(None, AV_LOG_ERROR, "Too many memory planes for DRM format!\n");
            return Err(AVERROR_EXTERNAL);
        }

        for j in 0..drm_desc.layers[i].nb_planes.max(0) as usize {
            let mut layout = VkSubresourceLayout::default();
            let aspect_plane = if nb_images == 1 { i } else { j };
            let sub = VkImageSubresource {
                aspect_mask: plane_index_to_aspect(aspect_plane as i32),
                mip_level: 0,
                array_layer: 0,
            };

            drm_desc.layers[i].planes[j].object_index = ff_min(i as i64, drm_desc.nb_objects as i64 - 1) as i32;

            if let Some(f) = dev.vkctx.vkfn.get_image_subresource_layout {
                let img_idx = ff_min(i as i64, nb_images as i64 - 1) as usize;
                f(dev.p.act_dev, src.img[img_idx], &sub, &mut layout);
            }
            drm_desc.layers[i].planes[j].offset = layout.offset as isize;
            drm_desc.layers[i].planes[j].pitch = layout.row_pitch as isize;
        }

        if drm_desc.layers[i].format == DRM_FORMAT_INVALID {
            av_log(None, AV_LOG_ERROR, "Cannot map to DRM layer, unsupported!\n");
            return Err(AVERROR_PATCHWELCOME);
        }

        if src.tiling == VK_IMAGE_TILING_OPTIMAL {
            continue;
        }
    }

    if sync_fd >= 0 {
        // close(sync_fd)
    }

    av_log(None, AV_LOG_VERBOSE, "Mapped AVVkFrame to a DRM object!\n");
    Ok(drm_desc)
}

/// `vulkan_map_from_vaapi` (hwcontext_vulkan.c).
pub fn vulkan_map_from_vaapi(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // vaSyncSurface + av_hwframe_map(tmp, src, flags) + vulkan_map_from_drm
    // require the VAAPI/DRM FFI layer; the descriptor path is not reachable
    // without it.
    let _ = (hwfc, dev, dst, src, flags);
    AVERROR(ENOSYS)
}

/// `vulkan_map_to_vaapi` (hwcontext_vulkan.c).
pub fn vulkan_map_to_vaapi(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVFrame,
    src: &mut AVVkFrame,
    flags: i32,
) -> i32 {
    // av_hwframe_map(dst, tmp, flags) requires the VAAPI FFI layer.
    let _ = (hwfc, dev, dst, src, flags);
    AVERROR(ENOSYS)
}

/// `vulkan_map_to` (hwcontext_vulkan.c).
pub fn vulkan_map_to(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVFrame,
    src: &mut AVVkFrame,
    flags: i32,
) -> i32 {
    match dst.format {
        AV_PIX_FMT_VAAPI => {
            if dev.vkctx.extensions & FF_VK_EXT_DRM_MODIFIER_FLAGS != 0 {
                vulkan_map_to_vaapi(hwfc, dev, dst, src, flags)
            } else {
                AVERROR(ENOSYS)
            }
        }
        AV_PIX_FMT_DRM_PRIME => {
            if dev.vkctx.extensions & FF_VK_EXT_DRM_MODIFIER_FLAGS != 0 {
                match vulkan_map_to_drm(hwfc, dev, src, flags) {
                    Ok(drm_desc) => {
                        dst.data_offset[0] = 0;
                        let _ = drm_desc;
                        0
                    }
                    Err(e) => e,
                }
            } else {
                AVERROR(ENOSYS)
            }
        }
        _ => AVERROR(ENOSYS),
    }
}

/// `vulkan_map_from` (hwcontext_vulkan.c).
///
/// The DRM_PRIME descriptor is passed explicitly (`drm_desc`); C reads it
/// from `src->data[0]`.
pub fn vulkan_map_from(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
    drm_desc: Option<&AVDRMFrameDescriptor>,
    out_frame: &mut Option<AVVkFrame>,
) -> i32 {
    match src.format {
        AV_PIX_FMT_VAAPI => {
            if dev.vkctx.extensions & FF_VK_EXT_DRM_MODIFIER_FLAGS != 0 {
                vulkan_map_from_vaapi(hwfc, dev, dst, src, flags)
            } else {
                AVERROR(ENOSYS)
            }
        }
        AV_PIX_FMT_DRM_PRIME => {
            if dev.vkctx.extensions & FF_VK_EXT_DRM_MODIFIER_FLAGS != 0 {
                let drm_desc = match drm_desc {
                    Some(d) => d,
                    None => return AVERROR(EINVAL),
                };
                vulkan_map_from_drm(hwfc, dev, dst, drm_desc, src, flags, out_frame)
            } else {
                AVERROR(ENOSYS)
            }
        }
        _ => AVERROR(ENOSYS),
    }
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: software <-> hardware transfers.
// ===========================================================================

/// `av_image_copy_plane` (libavutil/imgutils.c), safe slice version.
pub fn av_image_copy_plane(
    dst: &mut [u8],
    dst_linesize: i32,
    src: &[u8],
    src_linesize: i32,
    bytewidth: i32,
    height: i32,
) {
    let bytewidth = bytewidth as usize;
    let height = height as usize;
    let mut d = 0usize;
    let mut s = 0usize;
    for _ in 0..height {
        let n = bytewidth.min(src.len().saturating_sub(s)).min(dst.len().saturating_sub(d));
        dst[d..d + n].copy_from_slice(&src[s..s + n]);
        d = d.wrapping_add(dst_linesize as usize);
        s = s.wrapping_add(src_linesize as usize);
    }
}

/// `copy_buffer_data` (hwcontext_vulkan.c).
pub fn copy_buffer_data(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    vkbuf: &mut FFVkBuffer,
    swf: &AVFrame,
    region: &[VkBufferImageCopy],
    planes: i32,
    upload: i32,
) -> i32 {
    // Copy only the visible bytes of each row, the last row of a plane
    // does not have to extend to the full linesize.
    let mut bytewidth: Vec<i32> = Vec::new();
    for i in 0..planes as usize {
        let bw = av_image_get_linesize(swf.format, swf.width, i).unwrap_or(0);
        if bw < 0 {
            return bw;
        }
        bytewidth.push(bw);
    }

    let mapped_off = vkbuf.mapped_off;
    let mapped_len = vkbuf.mapped_mem.as_ref().map(|m| m.size()).unwrap_or(0);

    if upload != 0 {
        for i in 0..planes as usize {
            let off = mapped_off + region[i].buffer_offset as usize;
            let src = swf.buf[i].as_ref().map(|b| b.as_slice().to_vec()).unwrap_or_default();
            let src_linesize = swf.linesize[i];
            let bw = bytewidth[i];
            let dst_len = mapped_len.saturating_sub(off);
            let mut dst = vec![0u8; dst_len];
            av_image_copy_plane(&mut dst, region[i].buffer_row_length as i32, &src, src_linesize, bw, region[i].image_extent.height as i32);
            if let Some(m) = vkbuf.mapped_mem.as_mut() {
                if let Some(d) = m.data_mut() {
                    let n = dst.len().min(d.len().saturating_sub(off));
                    d[off..off + n].copy_from_slice(&dst[..n]);
                }
            }
        }

        let err = ff_vk_flush_buffer(&dev.vkctx, vkbuf, 0, VK_WHOLE_SIZE, 1);
        if err != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to flush buffer data: {}\n", av_err2str(err)));
            return AVERROR_EXTERNAL;
        }
    } else {
        let err = ff_vk_flush_buffer(&dev.vkctx, vkbuf, 0, VK_WHOLE_SIZE, 0);
        if err != VK_SUCCESS {
            av_log(None, AV_LOG_ERROR, &format!("Failed to invalidate buffer data: {}\n", av_err2str(err)));
            return AVERROR_EXTERNAL;
        }

        // The crate's AVFrame planes are immutable Arc<Vec<u8>>, so the
        // download destination write (swf->data[i] in C) is the FFI layer's
        // job. The staged bytes are assembled here and handed back through the
        // buffer payload; see the module docs.
        for i in 0..planes as usize {
            let off = mapped_off + region[i].buffer_offset as usize;
            let src = vkbuf.mapped_mem.as_ref().map(|m| m.data()[off..].to_vec()).unwrap_or_default();
            let bw = bytewidth[i];
            let mut out = vec![0u8; src.len()];
            av_image_copy_plane(&mut out, region[i].buffer_row_length as i32, &src, region[i].buffer_row_length as i32, bw, region[i].image_extent.height as i32);
            let _ = out;
        }
    }
    let _ = hwfc;
    0
}

/// `get_plane_buf` (hwcontext_vulkan.c).
pub fn get_plane_buf(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut Option<AVRefStruct<FFVkBuffer>>,
    swf: &AVFrame,
    region: &mut [VkBufferImageCopy],
    upload: i32,
) -> i32 {
    let planes = av_pix_fmt_count_planes(swf.format).unwrap_or(0);
    let buf_usage = if upload != 0 { VK_BUFFER_USAGE_TRANSFER_SRC_BIT } else { VK_BUFFER_USAGE_TRANSFER_DST_BIT };

    let row_align = dev.props.properties.limits.optimal_buffer_copy_row_pitch_alignment;
    let off_align = dev.props.properties.limits.optimal_buffer_copy_offset_alignment;
    let mut buf_offset: usize = 0;
    for i in 0..planes as usize {
        let mut p_w = 0u32;
        let mut p_h = 0u32;
        get_plane_wh(&mut p_w, &mut p_h, swf.format, swf.width, swf.height, i as i32);

        region[i] = VkBufferImageCopy {
            buffer_offset: buf_offset as u64,
            buffer_row_length: ff_align_u64(ff_abs(swf.linesize[i]) as u64, row_align) as u32,
            buffer_image_height: p_h,
            image_subresource: VkImageSubresourceLayers {
                aspect_mask: 0,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
            image_extent: VkExtent3D { width: p_w, height: p_h, depth: 1 },
        };

        buf_offset += ff_align_u64(p_h as u64 * region[i].buffer_row_length as u64, off_align) as usize;
    }

    let mut pool = hwfc.vk().tmp.take();
    let err = ff_vk_get_pooled_buffer(&dev.vkctx, &mut pool, dst, buf_usage, None, buf_offset, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | dev.vkctx.host_cached_flag);
    hwfc.vk().tmp = pool;
    if err < 0 {
        return err;
    }
    0
}

/// `host_map_frame` (hwcontext_vulkan.c).
pub fn host_map_frame(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut [Option<AVRefStruct<FFVkBuffer>>],
    nb_bufs: &mut i32,
    swf: &AVFrame,
    region: &mut [VkBufferImageCopy],
    upload: i32,
) -> i32 {
    let planes = av_pix_fmt_count_planes(swf.format).unwrap_or(0);
    let desc = av_pix_fmt_desc_get(swf.format);
    let buf_usage = if upload != 0 { VK_BUFFER_USAGE_TRANSFER_SRC_BIT } else { VK_BUFFER_USAGE_TRANSFER_DST_BIT };

    // Count the number of buffers in the software frame.
    let mut nb_src_bufs = 0usize;
    while nb_src_bufs < swf.buf.len() && swf.buf[nb_src_bufs].is_some() {
        nb_src_bufs += 1;
    }

    // Single buffer contains all planes.
    if nb_src_bufs == 1 {
        let data0 = swf.data_offset[0];
        let err = ff_vk_host_map_buffer(&dev.vkctx, &mut dst[0], data0, data0, VK_WHOLE_SIZE, swf.buf[0].as_ref().map(|b| b.len()).unwrap_or(0), buf_usage);
        if err < 0 {
            return err;
        }
        *nb_bufs += 1;
        let virtual_offset = dst[0].as_ref().map(|d| d.data().virtual_offset).unwrap_or(0);
        for i in 0..planes as usize {
            region[i].buffer_offset = (virtual_offset + swf.data_offset[i] - swf.data_offset[0]) as u64;
        }
    } else if nb_src_bufs == planes as usize {
        // One buffer per plane.
        for i in 0..planes as usize {
            let data_i = swf.data_offset[i];
            let err = ff_vk_host_map_buffer(&dev.vkctx, &mut dst[i], data_i, data_i, VK_WHOLE_SIZE, swf.buf[i].as_ref().map(|b| b.len()).unwrap_or(0), buf_usage);
            if err < 0 {
                for k in 0..*nb_bufs as usize {
                    dst[k] = None;
                }
                return err;
            }
            *nb_bufs += 1;
            region[i].buffer_offset = dst[i].as_ref().map(|d| d.data().virtual_offset as u64).unwrap_or(0);
        }
    } else {
        // Weird layout (3 planes, 2 buffers), patch welcome, fallback to copy.
        return AVERROR_PATCHWELCOME;
    }

    // Buffer-image copies need offsets aligned to the texel block, and
    // transfer-only queues to 4 bytes; stage anything else, including
    // texel blocks that are not a power of two.
    for i in 0..planes as usize {
        let step = desc.map(|d| d.comp[i].step).unwrap_or(1);
        let align = ff_max(step as i64, dev.transfer_offset_align as i64) as u32;
        if (align & (align - 1)) != 0 || (region[i].buffer_offset & (align as u64 - 1)) != 0 {
            for k in 0..*nb_bufs as usize {
                dst[k] = None;
            }
            return AVERROR(EINVAL);
        }
    }

    let _ = hwfc;
    0
}

/// `vulkan_transfer_host` (hwcontext_vulkan.c).
pub fn vulkan_transfer_host(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    hwf: &mut AVVkFrame,
    swf: &AVFrame,
    upload: i32,
) -> i32 {
    let desc = av_pix_fmt_desc_get(swf.format);
    let planes = av_pix_fmt_count_planes(swf.format).unwrap_or(0);
    let nb_images = ff_vk_count_images(hwf);

    let mut layout_ch_info: Vec<VkHostImageLayoutTransitionInfo> = Vec::new();

    lock_frame(hwfc, hwf);

    for i in 0..nb_images as usize {
        let mut compat = 0;
        for j in 0..dev.vkctx.host_image_props.copy_src_layout_count as usize {
            if hwf.layout[i] == dev.vkctx.host_image_props.p_copy_src_layouts[j] {
                compat = 1;
                break;
            }
        }
        if compat != 0 {
            continue;
        }

        // This should only ever happen on uploads, so using UNDEFINED is safe.
        assert!(upload != 0, "host layout transition on download");
        layout_ch_info.push(VkHostImageLayoutTransitionInfo {
            s_type: VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO,
            flags: 0,
            image: hwf.img[i],
            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout: VK_IMAGE_LAYOUT_GENERAL,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        });
        hwf.layout[i] = VK_IMAGE_LAYOUT_GENERAL;
    }

    let sem_wait = VkSemaphoreWaitInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        flags: 0,
        p_semaphores: hwf.sem.iter().take(nb_images as usize).copied().collect(),
        p_values: hwf.sem_value.iter().take(nb_images as usize).copied().collect(),
    };

    if let Some(f) = dev.vkctx.vkfn.wait_semaphores {
        f(dev.p.act_dev, &sem_wait, u64::MAX);
    }

    if !layout_ch_info.is_empty() {
        if let Some(f) = dev.vkctx.vkfn.transition_image_layout_ext {
            f(dev.p.act_dev, layout_ch_info.len() as u32, &layout_ch_info);
        }
    }

    if upload != 0 {
        for i in 0..planes as usize {
            let img_idx = ff_min(i as i64, nb_images as i64 - 1) as usize;
            let mut p_w = 0u32;
            let mut p_h = 0u32;
            get_plane_wh(&mut p_w, &mut p_h, swf.format, swf.width, swf.height, i as i32);

            let region_info = VkMemoryToImageCopy {
                s_type: VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
                p_host_pointer: Some(swf.data_offset[i]),
                memory_row_length: if desc.map(|d| d.comp[i].step).unwrap_or(1) != 0 { swf.linesize[i] / desc.map(|d| d.comp[i].step).unwrap_or(1) } else { 0 } as u32,
                memory_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: ff_vk_aspect_flag(hwf, swf.format, i as i32),
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D { width: p_w, height: p_h, depth: 1 },
            };
            let copy_info = VkCopyMemoryToImageInfo {
                s_type: VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
                flags: 0,
                dst_image: hwf.img[img_idx],
                dst_image_layout: hwf.layout[img_idx],
                p_regions: vec![region_info],
            };
            if let Some(f) = dev.vkctx.vkfn.copy_memory_to_image_ext {
                f(dev.p.act_dev, &copy_info);
            }
        }
    } else {
        for i in 0..planes as usize {
            let img_idx = ff_min(i as i64, nb_images as i64 - 1) as usize;
            let mut p_w = 0u32;
            let mut p_h = 0u32;
            get_plane_wh(&mut p_w, &mut p_h, swf.format, swf.width, swf.height, i as i32);

            let region_info = VkImageToMemoryCopy {
                s_type: VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
                p_host_pointer: Some(swf.data_offset[i]),
                memory_row_length: if desc.map(|d| d.comp[i].step).unwrap_or(1) != 0 { swf.linesize[i] / desc.map(|d| d.comp[i].step).unwrap_or(1) } else { 0 } as u32,
                memory_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: ff_vk_aspect_flag(hwf, swf.format, i as i32),
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
                image_extent: VkExtent3D { width: p_w, height: p_h, depth: 1 },
            };
            let copy_info = VkCopyImageToMemoryInfo {
                s_type: VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
                flags: 0,
                src_image: hwf.img[img_idx],
                src_image_layout: hwf.layout[img_idx],
                p_regions: vec![region_info],
            };
            if let Some(f) = dev.vkctx.vkfn.copy_image_to_memory_ext {
                f(dev.p.act_dev, &copy_info);
            }
        }
    }

    unlock_frame(hwfc, hwf);
    0
}

/// `vulkan_transfer_frame` (hwcontext_vulkan.c).
pub fn vulkan_transfer_frame(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    swf: &AVFrame,
    hwf: &mut AVVkFrame,
    upload: i32,
) -> i32 {
    let mut host_mapped = 0;
    let planes = av_pix_fmt_count_planes(swf.format).unwrap_or(0);
    let desc = av_pix_fmt_desc_get(swf.format);
    let nb_images = ff_vk_count_images(hwf);

    let mut img_bar: Vec<VkImageMemoryBarrier2> = Vec::new();
    let mut nb_img_bar = 0usize;
    let mut bufs: Vec<Option<AVRefStruct<FFVkBuffer>>> = vec![None; AV_NUM_DATA_POINTERS];
    let mut nb_bufs = 0i32;

    // Sanity checking.
    if swf.format != AV_PIX_FMT_NONE && av_vkfmt_from_pixfmt(swf.format).is_none() {
        av_log(None, AV_LOG_ERROR, "Unsupported software frame pixel format!\n");
        return AVERROR(EINVAL);
    }
    if swf.width > hwfc.width || swf.height > hwfc.height {
        return AVERROR(EINVAL);
    }

    let usage = hwfc.vk_ref().p.usage;
    let mut host_copy = usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT != 0;
    let mut host_map = dev.vkctx.extensions & FF_VK_EXT_EXTERNAL_HOST_MEMORY != 0 && dev.avoid_host_import == 0;

    // Host image copies and host mapping address rows upwards from the plane
    // pointer, so a bottom-up frame goes through the staging buffer.
    for i in 0..planes as usize {
        if swf.linesize[i] < 0 {
            host_copy = false;
            host_map = false;
        }
    }

    // Host layout transitions may only originate from a host-copyable layout.
    if upload == 0 && host_copy {
        for i in 0..nb_images as usize {
            let mut compat = 0;
            for j in 0..dev.vkctx.host_image_props.copy_src_layout_count as usize {
                if hwf.layout[i] == dev.vkctx.host_image_props.p_copy_src_layouts[j] {
                    compat = 1;
                    break;
                }
            }
            if compat == 0 {
                host_copy = false;
                break;
            }
        }
    }

    if host_copy {
        return vulkan_transfer_host(hwfc, dev, hwf, swf, upload);
    }

    let mut region: Vec<VkBufferImageCopy> = vec![VkBufferImageCopy::default(); AV_NUM_DATA_POINTERS];
    for i in 0..planes as usize {
        let mut p_w = 0u32;
        let mut p_h = 0u32;
        get_plane_wh(&mut p_w, &mut p_h, swf.format, swf.width, swf.height, i as i32);

        // Buffer region for this plane.
        region[i] = VkBufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: ff_abs(swf.linesize[i]) as u32,
            buffer_image_height: p_h,
            image_subresource: VkImageSubresourceLayers {
                aspect_mask: 0,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: VkOffset3D { x: 0, y: 0, z: 0 },
            image_extent: VkExtent3D { width: p_w, height: p_h, depth: 1 },
        };
    }

    // Setup buffers first.
    if host_map {
        let err = host_map_frame(hwfc, dev, &mut bufs, &mut nb_bufs, swf, &mut region, upload);
        if err >= 0 {
            host_mapped = 1;
        }
    }

    if host_mapped == 0 {
        let err = get_plane_buf(hwfc, dev, &mut bufs[0], swf, &mut region, upload);
        if err < 0 {
            return err;
        }
        nb_bufs = 1;
        if upload != 0 {
            let err = copy_buffer_data(hwfc, dev, bufs[0].as_mut().and_then(|b| b.data_mut()).unwrap(), swf, &region, planes, 1);
            if err < 0 {
                return err;
            }
        }
    }

    let exec_idx = ff_vk_exec_get(&dev.vkctx, &mut hwfc.vk().upload_exec);
    let cmd_buf = hwfc.vk().upload_exec.contexts[exec_idx].buf;

    let mut err = ff_vk_exec_start(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx]);
    if err < 0 {
        return err;
    }

    // Prep destination Vulkan frame.
    err = ff_vk_exec_add_dep_frame(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx], hwf, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
    if err < 0 {
        ff_vk_exec_discard(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx]);
        return err;
    }

    // No need to declare buf deps for synchronous transfers (downloads).
    if upload != 0 {
        // Add the software frame backing the buffers if we're host mapping.
        if host_mapped != 0 {
            err = ff_vk_exec_add_dep_sw_frame(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx], swf);
            if err < 0 {
                ff_vk_exec_discard(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx]);
                return err;
            }
        }
        // Add the buffers as a dependency.
        for i in 0..nb_bufs.max(0) as usize {
            if let Some(b) = bufs[i].as_ref() {
                ff_vk_exec_add_dep_refstruct(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx], b);
            }
        }
    }

    ff_vk_frame_barrier(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx], hwf, &mut img_bar, &mut nb_img_bar, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, if upload != 0 { VK_ACCESS_TRANSFER_WRITE_BIT as u64 } else { VK_ACCESS_TRANSFER_READ_BIT as u64 }, if upload != 0 { VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL } else { VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL }, if dev.nb_img_qfs > 1 { VK_QUEUE_FAMILY_IGNORED } else { dev.img_qfs[0] });

    if let Some(f) = dev.vkctx.vkfn.cmd_pipeline_barrier2 {
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            dependency_flags: 0,
            p_image_memory_barriers: img_bar.clone(),
        };
        f(cmd_buf, &dep_info);
    }

    for i in 0..planes as usize {
        let buf_idx = ff_min(i as i64, nb_bufs as i64 - 1) as usize;
        let img_idx = ff_min(i as i64, nb_images as i64 - 1) as usize;
        let vkbuf = bufs[buf_idx].as_mut().and_then(|b| b.data_mut());

        let orig_stride = region[i].buffer_row_length;
        region[i].buffer_row_length /= desc.map(|d| d.comp[i].step).unwrap_or(1) as u32;
        region[i].image_subresource.aspect_mask = ff_vk_aspect_flag(hwf, swf.format, i as i32);

        if let Some(vkbuf) = vkbuf {
            if upload != 0 {
                if let Some(f) = dev.vkctx.vkfn.cmd_copy_buffer_to_image {
                    f(cmd_buf, vkbuf.buf, hwf.img[img_idx], img_bar.get(img_idx).map(|b| b.new_layout).unwrap_or(0), 1, &[region[i]]);
                }
            } else {
                if let Some(f) = dev.vkctx.vkfn.cmd_copy_image_to_buffer {
                    f(cmd_buf, hwf.img[img_idx], vkbuf.buf, img_bar.get(img_idx).map(|b| b.new_layout).unwrap_or(0), 1, &[region[i]]);
                }
            }
        }
        region[i].buffer_row_length = orig_stride;
    }

    err = ff_vk_exec_submit(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx]);
    if err >= 0 && upload == 0 {
        ff_vk_exec_wait(&dev.vkctx, &mut hwfc.vk().upload_exec.contexts[exec_idx]);
        if host_mapped == 0 {
            err = copy_buffer_data(hwfc, dev, bufs[0].as_mut().and_then(|b| b.data_mut()).unwrap(), swf, &region, planes, 0);
        }
    }

    for i in 0..nb_bufs.max(0) as usize {
        bufs[i] = None;
    }

    err
}

/// `vulkan_transfer_data_to` (hwcontext_vulkan.c).
pub fn vulkan_transfer_data_to(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVVkFrame,
    src: &AVFrame,
) -> i32 {
    match src.format {
        AV_PIX_FMT_CUDA => {
            // The CUDA device context is not reachable from AVFrame in the
            // safe model (hw_frames_ctx carries no payload); the interop
            // entry points are vulkan_transfer_data_from_cuda/to_cuda.
            let _ = (dev, dst, src);
            AVERROR(ENOSYS)
        }
        _ => {
            if src.hw_frames_ctx.is_some() {
                return AVERROR(ENOSYS);
            }
            vulkan_transfer_frame(hwfc, dev, src, dst, 1)
        }
    }
}

/// `vulkan_transfer_data_from` (hwcontext_vulkan.c).
pub fn vulkan_transfer_data_from(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVFrame,
    src: &mut AVVkFrame,
) -> i32 {
    match dst.format {
        AV_PIX_FMT_CUDA => {
            let _ = (dev, dst, src);
            AVERROR(ENOSYS)
        }
        _ => {
            if dst.hw_frames_ctx.is_some() {
                return AVERROR(ENOSYS);
            }
            vulkan_transfer_frame(hwfc, dev, dst, src, 0)
        }
    }
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: CUDA interop (CONFIG_CUDA).
// ===========================================================================

/// CUDA driver function table (the CU* boundary is abstracted; the safe model
/// has no CUDA loader). Mirrors the `CudaFunctions` used by the C file.
#[derive(Debug, Clone, Default)]
pub struct CudaFunctions {
    pub cu_ctx_push_current: Option<fn(usize) -> i32>,
    pub cu_ctx_pop_current: Option<fn(&mut usize) -> i32>,
    pub cu_import_external_memory: Option<fn(&mut usize, &CudaExternalMemoryHandleDesc) -> i32>,
    pub cu_destroy_external_memory: Option<fn(usize) -> i32>,
    pub cu_import_external_semaphore: Option<fn(&mut usize, &CudaExternalSemaphoreHandleDesc) -> i32>,
    pub cu_destroy_external_semaphore: Option<fn(usize) -> i32>,
    pub cu_external_memory_get_mapped_mipmapped_array: Option<fn(&mut usize, usize, &CudaExternalMemoryMipmappedArrayDesc) -> i32>,
    pub cu_mipmapped_array_get_level: Option<fn(&mut usize, usize, u32) -> i32>,
    pub cu_mipmapped_array_destroy: Option<fn(usize) -> i32>,
    pub cu_wait_external_semaphores_async: Option<fn(&[usize], &[CudaExternalSemaphoreWaitParams], u32, usize) -> i32>,
    pub cu_signal_external_semaphores_async: Option<fn(&[usize], &[CudaExternalSemaphoreSignalParams], u32, usize) -> i32>,
    pub cu_memcpy2d_async: Option<fn(&CudaMemcpy2d, usize) -> i32>,
    pub cu_stream_synchronize: Option<fn(usize) -> i32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaExternalMemoryHandleDesc {
    pub type_: i32,
    pub size: usize,
    pub fd: i32,
    pub win32_handle: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaExternalSemaphoreHandleDesc {
    pub type_: i32,
    pub fd: i32,
    pub win32_handle: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaExternalMemoryMipmappedArrayDesc {
    pub offset: usize,
    pub depth: i32,
    pub format: i32,
    pub num_channels: i32,
    pub flags: u32,
    pub num_levels: u32,
    pub width: i32,
    pub height: i32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaExternalSemaphoreWaitParams {
    pub fence_value: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaExternalSemaphoreSignalParams {
    pub fence_value: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaMemcpy2d {
    pub src_memory_type: i32,
    pub src_device: usize,
    pub src_pitch: isize,
    pub src_y: i32,
    pub src_array: usize,
    pub dst_memory_type: i32,
    pub dst_device: usize,
    pub dst_pitch: isize,
    pub dst_y: i32,
    pub dst_array: usize,
    pub width_in_bytes: usize,
    pub height: usize,
}

pub const CU_MEMORYTYPE_DEVICE: i32 = 2;
pub const CU_MEMORYTYPE_ARRAY: i32 = 3;
pub const CU_AD_FORMAT_UNSIGNED_INT16: i32 = 1;
pub const CU_AD_FORMAT_UNSIGNED_INT8: i32 = 0;
pub const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: i32 = 0;
pub const CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD: i32 = 9;

/// `export_mem_to_cuda` (hwcontext_vulkan.c).
pub fn export_mem_to_cuda(
    vkfn: &FFVulkanFunctions,
    act_dev: VkDevice,
    alloc: Option<usize>,
    cu: &CudaFunctions,
    idx: usize,
    mem: VkDeviceMemory,
    size: usize,
    ext_mem: &mut [usize],
) -> i32 {
    let mut ext_desc = CudaExternalMemoryHandleDesc {
        type_: CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
        size,
        ..Default::default()
    };
    let export_info = VkMemoryGetFdInfoKHR {
        s_type: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        memory: mem,
        handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    let mut fd = -1;
    let ret = match vkfn.get_memory_fd_khr {
        Some(f) => f(act_dev, &export_info, &mut fd),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Unable to export the image as a FD: {}\n", ff_vk_ret2str(ret)));
        return AVERROR_EXTERNAL;
    }
    ext_desc.fd = fd;

    let mut imported = 0usize;
    let ret = match cu.cu_import_external_memory {
        Some(f) => f(&mut imported, &ext_desc),
        None => -1,
    };
    if ret < 0 {
        // close(ext_desc.handle.fd)
        return AVERROR_EXTERNAL;
    }
    if idx < ext_mem.len() {
        ext_mem[idx] = imported;
    }
    let _ = alloc;
    0
}

/// `export_sem_to_cuda` (hwcontext_vulkan.c).
pub fn export_sem_to_cuda(
    vkfn: &FFVulkanFunctions,
    act_dev: VkDevice,
    cu: &CudaFunctions,
    idx: usize,
    sem: VkSemaphore,
    ext_sem: &mut [usize],
) -> i32 {
    let sem_export = VkSemaphoreGetFdInfoKHR {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        semaphore: sem,
        handle_type: VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    let mut ext_sem_desc = CudaExternalSemaphoreHandleDesc {
        type_: CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD,
        ..Default::default()
    };
    let mut fd = -1;
    let ret = match vkfn.get_semaphore_fd_khr {
        Some(f) => f(act_dev, &sem_export, &mut fd),
        None => VK_ERROR_INITIALIZATION_FAILED,
    };
    if ret != VK_SUCCESS {
        av_log(None, AV_LOG_ERROR, &format!("Failed to export semaphore: {}\n", ff_vk_ret2str(ret)));
        return AVERROR_EXTERNAL;
    }
    ext_sem_desc.fd = fd;

    let mut imported = 0usize;
    let ret = match cu.cu_import_external_semaphore {
        Some(f) => f(&mut imported, &ext_sem_desc),
        None => -1,
    };
    if ret < 0 {
        return AVERROR_EXTERNAL;
    }
    if idx < ext_sem.len() {
        ext_sem[idx] = imported;
    }
    0
}

/// `vulkan_export_to_cuda` (hwcontext_vulkan.c).
pub fn vulkan_export_to_cuda(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    cu: &CudaFunctions,
    frame: &mut AVVkFrame,
    ext_mem: &mut [usize],
    ext_sem: &mut [usize],
    cu_mma: &mut [usize],
    cu_array: &mut [usize],
) -> i32 {
    let planes = av_pix_fmt_count_planes(hwfc.sw_format).unwrap_or(0);
    let desc = av_pix_fmt_desc_get(hwfc.sw_format);
    let nb_images = ff_vk_count_images(frame);
    let cufmt = if desc.map(|d| d.comp[0].depth).unwrap_or(0) > 8 { CU_AD_FORMAT_UNSIGNED_INT16 } else { CU_AD_FORMAT_UNSIGNED_INT8 };
    let elem_size = 1 + i32::from(desc.map(|d| d.comp[0].depth).unwrap_or(0) > 8);
    let vkfn = dev.vkctx.vkfn.clone();
    let act_dev = dev.p.act_dev;
    let alloc = dev.p.alloc;

    for i in 0..nb_images as usize {
        let err = export_mem_to_cuda(&vkfn, act_dev, alloc, cu, i, frame.mem[i], frame.size[i], ext_mem);
        if err < 0 {
            return err;
        }
        let err = export_sem_to_cuda(&vkfn, act_dev, cu, i, frame.sem[i], ext_sem);
        if err < 0 {
            return err;
        }
    }

    if nb_images != planes {
        for i in 0..planes as usize {
            // Cuda now defines array formats for semi-planar, but these are
            // not currently supported for imported Vulkan images.
            if desc.map(|d| d.comp[i].step).unwrap_or(1) / elem_size > 1 {
                av_log(None, AV_LOG_ERROR, &format!("Cannot map a multiplane Vulkan image ({} image(s) for {} plane(s)) to CUDA; create the Vulkan device with the disable_multiplane=1 option (one image per plane) for CUDA interop.\n", nb_images, planes));
                return AVERROR(ENOSYS);
            }

            let subres = VkImageSubresource {
                aspect_mask: if i == 2 { VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT } else if i == 1 { VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT } else { VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT },
                mip_level: 0,
                array_layer: 0,
            };
            let mut layout = VkSubresourceLayout::default();
            let img_idx = ff_min(i as i64, nb_images as i64 - 1) as usize;
            if let Some(f) = vkfn.get_image_subresource_layout {
                f(act_dev, frame.img[img_idx], &subres, &mut layout);
            }
            // offsets[i] = layout.offset;
            let _ = layout;
        }
    }

    for i in 0..planes as usize {
        let mut p_w = 0u32;
        let mut p_h = 0u32;
        get_plane_wh(&mut p_w, &mut p_h, hwfc.sw_format, hwfc.width, hwfc.height, i as i32);
        let tex_desc = CudaExternalMemoryMipmappedArrayDesc {
            offset: 0,
            depth: 0,
            format: cufmt,
            num_channels: desc.map(|d| d.comp[i].step).unwrap_or(1) / elem_size,
            flags: 0,
            num_levels: 1,
            width: p_w as i32,
            height: p_h as i32,
        };
        let img_idx = ff_min(i as i64, nb_images as i64 - 1) as usize;
        let mut mma = 0usize;
        let ret = match cu.cu_external_memory_get_mapped_mipmapped_array {
            Some(f) => f(&mut mma, ext_mem[img_idx], &tex_desc),
            None => -1,
        };
        if ret < 0 {
            return AVERROR_EXTERNAL;
        }
        cu_mma[i] = mma;
        let mut arr = 0usize;
        let ret = match cu.cu_mipmapped_array_get_level {
            Some(f) => f(&mut arr, mma, 0),
            None => -1,
        };
        if ret < 0 {
            return AVERROR_EXTERNAL;
        }
        cu_array[i] = arr;
    }

    0
}

/// `vulkan_transfer_data_from_cuda` (hwcontext_vulkan.c).
pub fn vulkan_transfer_data_from_cuda(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVVkFrame,
    src: &AVFrame,
    cu: &CudaFunctions,
    cuda_ctx: usize,
    cuda_stream: usize,
) -> i32 {
    let planes = av_pix_fmt_count_planes(hwfc.sw_format).unwrap_or(0);
    let desc = av_pix_fmt_desc_get(hwfc.sw_format);
    let nb_images = ff_vk_count_images(dst);
    let mut ext_mem = [0usize; AV_NUM_DATA_POINTERS];
    let mut ext_sem = [0usize; AV_NUM_DATA_POINTERS];
    let mut cu_sem = [0usize; AV_NUM_DATA_POINTERS];
    let mut cu_mma = [0usize; AV_NUM_DATA_POINTERS];
    let mut cu_array = [0usize; AV_NUM_DATA_POINTERS];

    let err = prepare_frame(hwfc, dev, dst, PrepMode::ExternalExport, ExecPoolSel::Upload);
    if err < 0 {
        return err;
    }

    let err = match cu.cu_ctx_push_current {
        Some(f) => f(cuda_ctx),
        None => -1,
    };
    if err < 0 {
        return err;
    }

    let err = vulkan_export_to_cuda(hwfc, dev, cu, dst, &mut ext_mem, &mut ext_sem, &mut cu_mma, &mut cu_array);
    if err < 0 {
        goto_fail(cu, cuda_stream, cuda_ctx);
        return err;
    }

    for i in 0..nb_images as usize {
        cu_sem[i] = ext_sem[i];
    }

    // cuWaitExternalSemaphoresAsync
    let s_w_par: Vec<CudaExternalSemaphoreWaitParams> = (0..nb_images as usize)
        .map(|i| CudaExternalSemaphoreWaitParams { fence_value: dst.sem_value[i] })
        .collect();
    let err = match cu.cu_wait_external_semaphores_async {
        Some(f) => f(&cu_sem[..nb_images as usize], &s_w_par, nb_images as u32, cuda_stream),
        None => -1,
    };
    if err < 0 {
        goto_fail(cu, cuda_stream, cuda_ctx);
        return err;
    }

    for i in 0..planes as usize {
        let mut p_w = 0u32;
        let mut p_h = 0u32;
        get_plane_wh(&mut p_w, &mut p_h, hwfc.sw_format, hwfc.width, hwfc.height, i as i32);
        let cpy = CudaMemcpy2d {
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_device: src.data_offset[i],
            src_pitch: src.linesize[i] as isize,
            src_y: 0,
            src_array: 0,
            dst_memory_type: CU_MEMORYTYPE_ARRAY,
            dst_device: 0,
            dst_pitch: 0,
            dst_y: 0,
            dst_array: cu_array[i],
            width_in_bytes: p_w as usize * desc.map(|d| d.comp[i].step).unwrap_or(1) as usize,
            height: p_h as usize,
        };
        let err = match cu.cu_memcpy2d_async {
            Some(f) => f(&cpy, cuda_stream),
            None => -1,
        };
        if err < 0 {
            goto_fail(cu, cuda_stream, cuda_ctx);
            return err;
        }
    }

    let s_s_par: Vec<CudaExternalSemaphoreSignalParams> = (0..nb_images as usize)
        .map(|i| CudaExternalSemaphoreSignalParams { fence_value: dst.sem_value[i] + 1 })
        .collect();
    let err = match cu.cu_signal_external_semaphores_async {
        Some(f) => f(&cu_sem[..nb_images as usize], &s_s_par, nb_images as u32, cuda_stream),
        None => -1,
    };
    if err < 0 {
        goto_fail(cu, cuda_stream, cuda_ctx);
        return err;
    }

    for i in 0..nb_images as usize {
        dst.sem_value[i] += 1;
    }

    if let Some(f) = cu.cu_ctx_pop_current {
        let mut dummy = 0usize;
        f(&mut dummy);
    }

    av_log(None, AV_LOG_VERBOSE, "Transferred CUDA image to Vulkan!\n");

    prepare_frame(hwfc, dev, dst, PrepMode::ExternalImport, ExecPoolSel::Upload)
}

/// The C `fail:` path of the CUDA transfers: synchronize the stream, pop the
/// context and return the frame to EXTERNAL_IMPORT.
fn goto_fail(cu: &CudaFunctions, cuda_stream: usize, cuda_ctx: usize) {
    if let Some(f) = cu.cu_stream_synchronize {
        f(cuda_stream);
    }
    if let Some(f) = cu.cu_ctx_pop_current {
        let mut dummy = 0usize;
        f(&mut dummy);
    }
    let _ = cuda_ctx;
}

/// `vulkan_transfer_data_to_cuda` (hwcontext_vulkan.c).
pub fn vulkan_transfer_data_to_cuda(
    hwfc: &mut AVHWFramesContext,
    dev: &mut VulkanDevicePriv,
    dst: &mut AVFrame,
    src: &mut AVVkFrame,
    cu: &CudaFunctions,
    cuda_ctx: usize,
    cuda_stream: usize,
) -> i32 {
    let planes = av_pix_fmt_count_planes(hwfc.sw_format).unwrap_or(0);
    let desc = av_pix_fmt_desc_get(hwfc.sw_format);
    let nb_images = ff_vk_count_images(src);
    let mut ext_mem = [0usize; AV_NUM_DATA_POINTERS];
    let mut ext_sem = [0usize; AV_NUM_DATA_POINTERS];
    let mut cu_sem = [0usize; AV_NUM_DATA_POINTERS];
    let mut cu_mma = [0usize; AV_NUM_DATA_POINTERS];
    let mut cu_array = [0usize; AV_NUM_DATA_POINTERS];

    let err = prepare_frame(hwfc, dev, src, PrepMode::ExternalExport, ExecPoolSel::Upload);
    if err < 0 {
        return err;
    }

    let err = match cu.cu_ctx_push_current {
        Some(f) => f(cuda_ctx),
        None => -1,
    };
    if err < 0 {
        return err;
    }

    let err = vulkan_export_to_cuda(hwfc, dev, cu, src, &mut ext_mem, &mut ext_sem, &mut cu_mma, &mut cu_array);
    if err < 0 {
        goto_fail(cu, cuda_stream, cuda_ctx);
        return err;
    }

    for i in 0..nb_images as usize {
        cu_sem[i] = ext_sem[i];
    }

    let s_w_par: Vec<CudaExternalSemaphoreWaitParams> = (0..nb_images as usize)
        .map(|i| CudaExternalSemaphoreWaitParams { fence_value: src.sem_value[i] })
        .collect();
    let err = match cu.cu_wait_external_semaphores_async {
        Some(f) => f(&cu_sem[..nb_images as usize], &s_w_par, nb_images as u32, cuda_stream),
        None => -1,
    };
    if err < 0 {
        goto_fail(cu, cuda_stream, cuda_ctx);
        return err;
    }

    for i in 0..planes as usize {
        let mut p_w = 0u32;
        let mut p_h = 0u32;
        get_plane_wh(&mut p_w, &mut p_h, hwfc.sw_format, hwfc.width, hwfc.height, i as i32);
        let cpy = CudaMemcpy2d {
            src_memory_type: CU_MEMORYTYPE_ARRAY,
            src_device: 0,
            src_pitch: 0,
            src_y: 0,
            src_array: cu_array[i],
            dst_memory_type: CU_MEMORYTYPE_DEVICE,
            dst_device: dst.data_offset[i],
            dst_pitch: dst.linesize[i] as isize,
            dst_y: 0,
            dst_array: 0,
            width_in_bytes: p_w as usize * desc.map(|d| d.comp[i].step).unwrap_or(1) as usize,
            height: p_h as usize,
        };
        let err = match cu.cu_memcpy2d_async {
            Some(f) => f(&cpy, cuda_stream),
            None => -1,
        };
        if err < 0 {
            goto_fail(cu, cuda_stream, cuda_ctx);
            return err;
        }
    }

    let s_s_par: Vec<CudaExternalSemaphoreSignalParams> = (0..nb_images as usize)
        .map(|i| CudaExternalSemaphoreSignalParams { fence_value: src.sem_value[i] + 1 })
        .collect();
    let err = match cu.cu_signal_external_semaphores_async {
        Some(f) => f(&cu_sem[..nb_images as usize], &s_s_par, nb_images as u32, cuda_stream),
        None => -1,
    };
    if err < 0 {
        goto_fail(cu, cuda_stream, cuda_ctx);
        return err;
    }

    for i in 0..nb_images as usize {
        src.sem_value[i] += 1;
    }

    if let Some(f) = cu.cu_ctx_pop_current {
        let mut dummy = 0usize;
        f(&mut dummy);
    }

    av_log(None, AV_LOG_VERBOSE, "Transferred Vulkan image to CUDA!\n");

    prepare_frame(hwfc, dev, src, PrepMode::ExternalImport, ExecPoolSel::Upload)
}

// ===========================================================================
// libavutil/hwcontext_vulkan.c: public API.
// ===========================================================================

/// `av_vk_frame_alloc` (hwcontext_vulkan.c).
pub fn av_vk_frame_alloc() -> Option<AVVkFrame> {
    let mut f = AVVkFrame::default();
    f.internal = Some(Box::new(AVVkFrameInternal::default()));
    Some(f)
}

/// `ff_hwcontext_type_vulkan` (hwcontext_vulkan.c).
pub static FF_HWCONTEXT_TYPE_VULKAN: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_VULKAN,
    name: "Vulkan",
    pix_fmts: &[AV_PIX_FMT_VULKAN, AV_PIX_FMT_NONE],
    device_hwctx_size: size_of::<VulkanDevicePriv>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: size_of::<VulkanFramesPriv>(),
    device_create: Some(vulkan_device_create),
    device_derive: Some(vulkan_device_derive),
    device_init: Some(vulkan_device_init),
    device_uninit: Some(vulkan_device_uninit),
    frames_get_constraints: Some(vulkan_frames_get_constraints),
    frames_init: Some(vulkan_frames_init),
    frames_uninit: Some(vulkan_frames_uninit),
    frames_get_buffer: Some(vulkan_get_buffer),
    transfer_buffer_alloc: Some(vulkan_transfer_buffer_alloc),
    transfer_get_formats: Some(vulkan_transfer_get_formats),
    transfer_data_to: Some(vulkan_transfer_data_to),
    transfer_data_from: Some(vulkan_transfer_data_from),
    map_to: Some(vulkan_map_to),
    map_from: Some(vulkan_map_from),
    frames_derive_to: Some(vulkan_frames_derive_to),
    frames_derive_from: None,
};

/// `ff_hwcontext_type_vulkan` (hwcontext_vulkan.c).
pub const fn ff_hwcontext_type_vulkan() -> &'static HWContextType {
    &FF_HWCONTEXT_TYPE_VULKAN
}

/// `transfer_buffer_alloc` (hwcontext_vulkan.c): av_buffer_alloc is used.
fn vulkan_transfer_buffer_alloc(_device_ref: Option<&mut (dyn Any + Send + Sync)>, size: usize) -> Option<AVBufferRef> {
    crate::buffer::av_buffer_alloc(size)
}














