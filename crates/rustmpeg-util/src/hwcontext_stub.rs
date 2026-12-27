//! `libavutil/hwcontext_stub.c` (release/9.1) port: the `!CONFIG_VULKAN`
//! fallback definitions of the public Vulkan hwcontext entry points.
//!
//! Upstream wires the file into the build with
//! `OBJS-$(!CONFIG_VULKAN) += hwcontext_stub.o` (libavutil/Makefile), i.e. it
//! is compiled exactly when Vulkan support is disabled, in mutual exclusion
//! with `OBJS-$(CONFIG_VULKAN) += hwcontext_vulkan.o vulkan.o`. It then
//! supplies linkable definitions of `av_vkfmt_from_pixfmt()` and
//! `av_vk_frame_alloc()` — declared in `hwcontext_vulkan.h` — that
//! unconditionally return NULL, so code that links against the Vulkan
//! hwcontext API builds and fails gracefully at runtime instead of failing at
//! link time. The real implementations live in `hwcontext_vulkan.c` (frame
//! allocation) and `vulkan.c` (pixel-format mapping).
//!
//! API mapping vs the C file:
//! * The whole file is `#if !CONFIG_VULKAN`-guarded; the crate has no Vulkan
//!   backend, so this Rust module is the unconditional equivalent: these two
//!   stubs are the only definitions of the two symbols.
//! * `enum AVPixelFormat` is the crate's `i32` pixel-format id
//!   ([`crate::pixfmt`]); `AV_PIX_FMT_NONE` is `-1`.
//! * `VkFormat` / `AVVkFrame` are incomplete types in this translation unit
//!   (the C file only forward-declares them with file-local typedefs), so
//!   they are modelled as opaque zero-sized structs and the functions return
//!   raw pointers to them, exactly like the C signatures. The pointees are
//!   never dereferenced: both functions always return null.
//! * `NULL` maps to [`std::ptr::null`] / [`std::ptr::null_mut`].
//!
//! No unsafe code is needed (and the crate forbids it): creating a null raw
//! pointer is a safe operation.

use std::ptr;

/// Opaque stand-in for Vulkan's `VkFormat` enum (`vulkan/vulkan.h`).
///
/// In `hwcontext_stub.c` the type is only forward-declared
/// (`typedef enum VkFormat VkFormat;`), so its layout is irrelevant: the only
/// value ever produced is a null pointer. A future port of `hwcontext_vulkan.c`
/// will own the real definition; this placeholder exists so the stub
/// signatures stay type-faithful to the C header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkFormat {
    _private: [u8; 0],
}

/// Opaque stand-in for `struct AVVkFrame` (`hwcontext_vulkan.h`).
///
/// Same reasoning as [`VkFormat`]: the C stub only forward-declares the
/// struct (`typedef struct AVVkFrame AVVkFrame;`); the real layout (Vulkan
/// images, memory bindings, timeline semaphores) lives in `hwcontext_vulkan.c`
/// and is explicitly not part of the ABI ("the size of this structure is not
/// part of the ABI, to allocate you must use av_vk_frame_alloc()").
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AVVkFrame {
    _private: [u8; 0],
}

/// `const VkFormat *av_vkfmt_from_pixfmt(enum AVPixelFormat p)` — the
/// `!CONFIG_VULKAN` stub.
///
/// Returns NULL for every pixel format: with Vulkan disabled there is no
/// format mapping at all. (The real `av_vkfmt_from_pixfmt()` in `vulkan.c`
/// returns the per-plane `VkFormat` array for supported formats and NULL for
/// unsupported ones; the header documents the NULL return for unsupported
/// formats.) The argument `p` is never read.
pub fn av_vkfmt_from_pixfmt(_p: i32) -> *const VkFormat {
    ptr::null()
}

/// `AVVkFrame *av_vk_frame_alloc(void)` — the `!CONFIG_VULKAN` stub.
///
/// Returns NULL: with Vulkan disabled no `AVVkFrame` can be allocated. (The
/// real `av_vk_frame_alloc()` in `hwcontext_vulkan.c` returns a zeroed
/// `AVVkFrame` plus its internal update mutex, to be freed with `av_free()`.)
pub fn av_vk_frame_alloc() -> *mut AVVkFrame {
    ptr::null_mut()
}

#[cfg(test)]
mod tests {
    use super::{av_vk_frame_alloc, av_vkfmt_from_pixfmt, AVVkFrame, VkFormat};

    #[test]
    fn stub_functions_return_null() {
        assert!(av_vkfmt_from_pixfmt(0).is_null());
        assert!(av_vkfmt_from_pixfmt(-1).is_null());
        assert!(av_vkfmt_from_pixfmt(i32::MAX).is_null());
        assert!(av_vkfmt_from_pixfmt(i32::MIN).is_null());
        assert!(av_vk_frame_alloc().is_null());
        assert_eq!(av_vk_frame_alloc(), std::ptr::null_mut());
    }

    #[test]
    fn opaque_types_are_zero_sized() {
        assert_eq!(std::mem::size_of::<VkFormat>(), 0);
        assert_eq!(std::mem::size_of::<AVVkFrame>(), 0);
    }
}
