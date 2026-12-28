/* Minimal config.h stub for the me_cmp C oracle harness.
 * Only the macros referenced by the verbatim release/9.1 headers and
 * sources pulled into the harness are defined.  CONFIG_GPL=1 enables the
 * dct264_sad path; CONFIG_SNOW_*=0 disables the W53/W97 DWT hook; all
 * ARCH_* = 0 disables the SIMD dispatch (pure C reference paths). */
#ifndef CONFIG_H
#define CONFIG_H

#define CONFIG_GPL 1
#define CONFIG_SNOW_DECODER 1
#define CONFIG_SNOW_ENCODER 1
#define CONFIG_ME_CMP 1
#define CONFIG_MPEGVIDEOENCDSP 1
#define CONFIG_SMALL 0

#define ARCH_AARCH64 0
#define ARCH_ARM 0
#define ARCH_PPC 0
#define ARCH_RISCV 0
#define ARCH_X86 0
#define ARCH_MIPS 0
#define ARCH_X86_32 0
#define ARCH_LOONGARCH 0

#define HAVE_X86ASM 0
#define HAVE_INLINE_ASM 0
#define HAVE_MIPSFPU 0
#define HAVE_PRAGMA_DEPRECATED 0
#define HAVE_SIMD_ALIGN_64 0
#define HAVE_SIMD_ALIGN_32 0

#define HAVE_BIGENDIAN 0
#define HAVE_FAST_64BIT 1

#endif /* CONFIG_H */
