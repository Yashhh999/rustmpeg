//! `rustmpeg-swscale` - libswscale core: scaling and pixel-format conversion.
//!
//! Implemented paths (all scalar and oracle verified in
//! `tests/oracle_swscale.rs`):
//! - Direct unscaled YUV -> packed RGB converters (`yuv2rgb.c`
//!   `YUV420FUNC`/`YUV422FUNC` + `ff_yuv2rgb_c_init_tables`) for
//!   yuv420p/yuv422p/yuva420p -> rgb24/bgr24/rgba/bgra (alpha written for
//!   the `yuva2*` variants).
//! - Unscaled same-format / planar / gray / bit-depth copy converters
//!   (`swscale_unscaled.c` `planarCopyWrapper`, `packedCopyWrapper`),
//!   including the ordered-dither depth conversion tables.
//! - Semi-planar, packed YUV and 16-bit planar unscaled converters
//!   (`swscale_unscaled.c`): `planarToNv12Wrapper`, `nv12ToPlanarWrapper`,
//!   `planarToNv24Wrapper`, `nv24ToPlanarWrapper`, `nv24ToYuv420Wrapper`,
//!   `planarToYuy2/UyvyWrapper`, `yuv422pToYuy2/UyvyWrapper`,
//!   `yuyv/uyvyToYuv420/422Wrapper`, `yvu9ToYv12Wrapper`,
//!   `planarToP01xWrapper`/`planar8ToP01xleWrapper`, `bswap_16bpc`/
//!   `bswap_32bpc` and the palette wrappers (`palToRgbWrapper`,
//!   `palToGbrpWrapper`).
//! - Planar RGB wrappers (`swscale_unscaled.c`): `planarRgbToRgbWrapper`,
//!   `planarRgbaToRgbWrapper`, `planarRgbToplanarRgbWrapper`,
//!   `Rgb16ToPlanarRgb16Wrapper`, `planarRgb16ToRgb16Wrapper`,
//!   `rgbToPlanarRgbWrapper`, `rgbToPlanarRgbaWrapper` and the
//!   `rgbToRgbWrapper` byte-RGB conversion kernels (a subset of
//!   `rgb2rgb_template.c`/`rgb2rgb.c`).
//! - Bayer -> RGB24/RGB48/YUV420P (`bayer_to_rgb24_wrapper`,
//!   `bayer_to_rgb48_wrapper`, `bayer_to_yv12_wrapper` +
//!   `bayer_template.c`).
//! - `bgr24ToYv12Wrapper` (`rgb2rgb.c` `ff_rgb24toyv12_c`) including the
//!   `input_rgb2yuv_table` construction from `utils.c`.
//! - The general scaler graph (`slice.c` `initFilter`, `hscale.c` and
//!   `vscale.c` scalar kernels, `output.c`/`input.c` conversion plumbing) for
//!   8-bit planar YUV <-> packed RGB, packed YUV inputs and outputs
//!   (yuyv422/yvyu422/uyvy422/vyu444/ya8 plus the 8-bit ayuv/vuya/vuyx/uyva
//!   and monochrome destinations and the 16-bit packed destinations
//!   y210/y212/y216, xv30/v30x, xv36, xv48, ayuv64 and ya16), semi-planar
//!   inputs and outputs (nv12/nv21/nv16/nv24/nv42, p010/p012/p016,
//!   p210/p212/p216, p410/p412/p416, nv20, both endiannesses for the 16-bit
//!   families), 8/15/16/12/30-bit packed RGB inputs and outputs (including
//!   the ordered-dither writers, the BE 15/16/12-bit targets, ARGB/ABGR,
//!   the 8/4-bit pseudo-RGB writers with error diffusion in full-chroma mode,
//!   and the 16-bit rgb48/bgr48/rgba64/bgra64 writers, full and 1/2/X taps),
//!   16-bit packed RGB inputs (rgb48/bgr48/rgba64/bgra64, both endiannesses),
//!   gray and float-gray outputs (`yuv2plane1/X_float_c`), alpha sources
//!   (yuva420p -> rgba/bgra, packed RGB(A) -> alpha destinations), 9-16 bit
//!   little/big-endian planar sources, 9-16-bit semi-planar destinations
//!   (`yuv2p01xl1/lX/cX`, `yuv2nv12cX_16`), MSB planar YUV destinations
//!   (`yuv2msbplane1/X`), and planar RGB(A) outputs
//!   (`yuv2gbrp_full_X_c`, `yuv2gbrpmsb_full_X_c`,
//!   `yuv2gbrp16_full_X_c`, `yuv2gbrpf32_full_X_c`) with
//!   bilinear/bicubic/point filters, including full-chroma-interpolation
//!   outputs and range conversion. The `0rgb`/`rgb0`/`0bgr`/`bgr0`
//!   destinations are handled as the matching 32-bit packed layouts (the X
//!   byte carries alpha/max).
//!
//! Planar RGB(A) input covers 8-bit, 9-16-bit integer (including the MSB
//! variants), float32 and half-float GBRP/GBRAP. FFmpeg release/9.1 has no
//! swscale reader or writer for 32-bit integer planar RGB (GBRAP32LE/BE) at
//! all - `input.c`/`output.c` never list it and the FFmpeg CLI rejects it -
//! so those formats return `AVERROR(EINVAL)` in both directions. GBRPF16 is
//! input-only upstream as well. Packed YUV inputs (AYUV/VUYA/VUYX/UYVA,
//! XV30LE/V30XLE, XV36LE/BE, XV48LE/BE, AYUV64LE/BE, Y210LE/Y212LE/Y216LE)
//! and packed float RGB inputs (RGBF16/RGBAF16/RGBF32 LE/BE) are handled by
//! the general graph using the `input.c` readers. Not ported: direct
//! YUV -> packed RGB converters for the remaining exotic depths, the
//! new-graph-only XYZ12 format conversion, the YA8 palette cases (unreachable
//! upstream: `usePal` does not list YA8 - YA8 is handled by the general graph
//! instead), and the partial-width tails of the 8/4-bit dither converters
//! (see `tests/convert/README.md`).
//!
//! See `tests/convert/README.md` for the oracle fixture matrix.
//!
//! ## New graph API (`libswscale/format.c`, `graph.c`, `swscale_internal.h`)
//!
//! * `format` - the `SwsFormat` / `SwsColor` description objects, the legacy
//!   pixel-format support tables (`sws_isSupportedInput` /
//!   `sws_isSupportedOutput` / `sws_isSupportedEndiannessConversion`),
//!   format sanitization/inference (`ff_fmt_from_frame`, `ff_fmt_from_pixfmt`,
//!   `ff_infer_colors`, `ff_infer_chroma_loc`, `ff_sws_chroma_pos`) and the
//!   backend test predicates (`ff_test_fmt`, `sws_test_format`,
//!   `sws_test_frame`, `sws_is_noop`). The ops-based format analysis is
//!   compiled out upstream (`CONFIG_UNSTABLE == 0`).
//! * `graph` - the `SwsGraph` / `SwsPass` filter-graph machinery: pass
//!   allocation/linking/rollback, graph construction (`ff_sws_graph_init`,
//!   `init_passes`, `generate_3dlut`, `add_convert_pass`,
//!   `add_legacy_sws_pass`, `init_legacy_subpass`), metadata updates
//!   (`ff_sws_graph_reinit`, `ff_sws_graph_update_metadata`) and dispatch
//!   (`ff_sws_graph_run`, `get_field`). The legacy backend drives the crate's
//!   existing `Sws` conversion engine; the graph runs single-threaded.
//! * `internal` - the `SwsContext` option struct, the `SwsInternal` state
//!   subset, `Range`/`RangeList`, the `SwsColorMap`/`SwsLut3D` types and the
//!   `ff_sws_color_map_noop` / `ff_prim_superset` predicates.
//!
//! The new modules are exercised by `tests/oracle_swscale.rs`:
//! `oracle_graph_byte_exact` runs the `SwsGraph` API over all 677 oracle
//! fixtures (byte-exact) and `graph_format_support_predicates` checks the
//! legacy support table.

#![forbid(unsafe_code)]

pub mod convert;
pub mod filter;
pub mod fmt;
pub mod format;
pub mod general;
pub mod graph;
pub mod hscale;
pub mod internal;
pub mod options;
pub mod rgbconv;
pub mod bayer;
pub mod scale;
pub mod slice;
pub mod sws;
pub mod unscaled;
pub mod xyz;
pub mod yuv2rgb;

pub use convert::{convert_frame, sws_scale_frame, ConvertError};
pub use scale::{
    SwsContext, SWS_ACCURATE_RND, SWS_AREA, SWS_BICUBIC, SWS_BICUBLIN, SWS_BILINEAR,
    SWS_FAST_BILINEAR, SWS_FULL_CHR_H_INT, SWS_LANCZOS, SWS_POINT,
};
