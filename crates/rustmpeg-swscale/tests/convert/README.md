# Oracle fixtures for `oracle_swscale.rs`

Every fixture is a pair of raw frames plus a manifest line:

```
name src_fmt dst_fmt src_w src_h dst_w dst_h flags src_bytes ref_bytes
```

* `NAME.src` - raw input frame (rawvideo layout, tight linesizes).
* `NAME.ref` - raw output of the system FFmpeg 9.1 oracle.
* `flags` - the `SWS_*` scaler bits passed to the converter (1 = fast
  bilinear, 2 = bilinear, 4 = bicubic; the default).

## Generation

Sources come from `testsrc2` and are converted to the source pixel format
with FFmpeg (for odd sizes the source is `testsrc2=size=64x48,scale=WxH`
because `testsrc2` itself rounds odd sizes down):

```sh
ffmpeg -f lavfi -i testsrc2=size=64x48 -frames:v 1 -pix_fmt SRC -f rawvideo NAME.src
```

The reference is produced with the pure C swscale (`-cpuflags 0`), exactly
the code path this crate ports:

```sh
# same-size format conversion
ffmpeg -cpuflags 0 -filter_threads 1 -f rawvideo -pix_fmt SRC -s WxH -i NAME.src \
       -vf format=DST -pix_fmt DST -f rawvideo NAME.ref

# scaled conversion
ffmpeg -cpuflags 0 -filter_threads 1 -f rawvideo -pix_fmt SRC -s WxH -i NAME.src \
       -vf scale=DWxDH:flags=bicubic,format=DST -pix_fmt DST -f rawvideo NAME.ref
```

`-filter_threads 1` pins the graph to a single slice. Several unscaled
wrappers are slice-dependent (they set `dst_slice_align`), so multi-threaded
references would depend on the machine's CPU count.

Half-float planar RGB(A) sources (`gbrpf16le/be`, `gbrapf16le/be`) cannot
be written by the FFmpeg 9.1 CLI (they are input-only formats). Their `.src`
is produced from a `gbrpf32le/be`/`gbrapf32le/be` frame generated the same
way, then narrowed to binary16 with numpy (`>f2`/`<f2`):

```sh
ffmpeg -f lavfi -i testsrc2=size=64x48 -frames:v 1 -vf format=gbrpf32le \
       -pix_fmt gbrpf32le -f rawvideo tmp_f32
python -c "import numpy as np; np.fromfile('tmp_f32','<f4').astype(np.float16).tofile('NAME.src')"
```

The reference is then the normal oracle command with `-pix_fmt gbrpf16le` and
`-i NAME.src`.

Packed float RGB sources (`rgbf32le/be`, `rgbf16le/be`, `rgbaf16le/be`) are
input-only in FFmpeg 9.1 as well. Their `.src` is built from a `gbrpf32le`
testsrc2 frame: the G/B/R planes are interleaved to R,G,B for RGBF32, narrowed
to binary16 for RGBF16, and extended with the `X*4+Y*2` alpha ramp for
RGBAF16 (written with numpy `<f4`/`>f4`/`<f2`/`>f2`). The reference is the
normal oracle command with `-pix_fmt` set to the packed float format.

Packed YUV alpha fixtures (`*_alpha_to_*`) use the same `X*4+Y*2` alpha ramp
converted with `format=ayuv`, `format=vuya`, `format=uyva` or
`format=ayuv64le/be` before rawvideo output.

Bayer sources have no testsrc2 counterpart; their `.src` is a gray/gray16
ramp reinterpreted as raw Bayer data, and the reference is generated from
that exact file:

The packed-RGB(A) fixtures whose name contains `_alpha` use a source with a
synthetic alpha ramp (testsrc2's alpha channel is constant 255), so the alpha
readers are exercised with non-trivial values:

```sh
ffmpeg -f lavfi -i testsrc2=size=64x48 -frames:v 1 \
       -vf "format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='X*4+Y*2'" \
       -pix_fmt rgba NAME.src
```

The `yuva420p_alpha_to_*` fixtures use the same alpha ramp carried into a
planar YUV+alpha source:

```sh
ffmpeg -f lavfi -i testsrc2=size=64x48 -frames:v 1 \
       -vf "format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='X*4+Y*2',format=yuva420p" \
       -pix_fmt yuva420p NAME.src
```

## Matrix

| fixture | path exercised |
| --- | --- |
| `yuv420p_to_rgb24/bgr24/rgba/bgra` | direct `yuv2rgb_c_24_*` / `yuv2rgb_c_32` (420) |
| `yuv422p_to_rgb24/bgr24` | direct converters (422) |
| `yuv420p_to_yuv420p`, `rgb24_to_rgb24` | unstrided same-format copy |
| `rgb24_to_bgr24` | `rgbToRgbWrapper`-class packed swap |
| `yuv420p_to_gray8`, `gray8_to_yuv420p` | planar copy + range conversion |
| `bgr24_to_yuv420p` | `ff_rgb24toyv12_c` |
| `yuv444p_to_rgb24/rgba` | full-chroma `yuv2packed*_full_*` |
| `gray8_to_rgb24` | gray chroma-ones path |
| `gray16le_to_rgb24` | 16-bit input hscale (`hScale16To15_c`) |
| `yuv420p_to_rgb24_{37x23,80x60,up_37x23_80x60}_bilinear` | hscale/vscale kernels + fast bilinear filters |
| `rgb24_to_yuv420p`, `rgb24_to_yuv420p_80x60_bicubic` | RGB -> YUV input conversion (8-bit and scaled) |
| `rgba_to_yuv420p` | 32-bit RGB -> YUV input conversion |
| `yuv420p_to_rgb24_{37x23,80x60,65x49}_bicubic` | multi-tap vertical bicubic (incl. full-chroma odd width) |
| `yuv420p_to_yuv420p_{37x23,80x60}_bicubic` | planar out, multi-tap vertical |
| `yuva420p_to_yuv420p` | alpha source, alpha destination absent |
| `gray16le_to_gray16le_80x60_bicubic`, `yuv420p16le_to_yuv420p16le_80x60_bicubic` | 16-bit planar output (2 bytes/sample rows) |
| `yuv420p16le_to_gray16le` | 16-bit range conversion (`*Range*16_c`) |
| `yuyv422_to_rgb24`, `uyvy422_to_rgb24`, `nv12_to_rgb24` | packed YUV / semi-planar input |
| `yuyv422_to_rgb24_80x60_bicubic`, `nv12_to_rgb24_37x23_bicubic` | packed YUV input, scaled |
| `yuyv422_to_rgb24_80x60_fastbilin` | packed YUV input, `SWS_FAST_BILINEAR` |
| `yuva420p_to_rgba/bgra` | direct `yuva2rgba_c` alpha converter |
| `yuva420p_to_rgba_80x60_bicubic`, `yuva420p_to_rgba_65x49_bicubic` | alpha plane through the general graph (X and full-chroma paths) |
| `yuva420p16le_to_rgba` | 16-bit alpha source |
| `gray16be_to_rgb24`, `yuv420p16be_to_rgb24`, `yuv422p16be_to_rgb24` | big-endian planar sources |
| `yuv420p10le_to_rgb24` | 10-bit planar source |
| `nv12_to_yuv420p`, `nv21_to_yuv420p` | `nv12ToPlanarWrapper` (semi-planar -> planar, both chroma orders) |
| `yuv420p_to_nv12`, `yuv420p_to_nv21`, `yuva420p_to_nv12` | `planarToNv12Wrapper` (alpha dropped) |
| `yuyv422_to_yuv420p`, `uyvy422_to_yuv420p` | `yuyv/uyvyToYuv420Wrapper` (chroma rows averaged vertically) |
| `yuyv422_to_yuva420p` | `yuyvToYuv420Wrapper` + alpha plane filled with 255 |
| `yuyv422_to_yuv422p`, `uyvy422_to_yuv422p` | `yuyv/uyvyToYuv422Wrapper` |
| `yuv422p_to_yuyv422`, `yuv422p_to_uyvy422` | `yuv422pToYuy2/UyvyWrapper` |
| `yuv420p_to_yuyv422_fastbilin`, `yuv420p_to_uyvy422_fastbilin` | `planarToYuy2/UyvyWrapper` (LQ path, `SWS_FAST_BILINEAR`) |
| `yuv420p16le/16be_to_yuv420p`, `yuv420p10le_to_yuv420p` | `planarCopyWrapper` dithered bit-depth reduction |
| `yuv420p_to_yuv420p16le/10le`, `yuv420p10le_to_yuv420p16le`, `gray8_to_gray16le` | `planarCopyWrapper` bit-depth increase |
| `gray16le_to_gray8` | `planarCopyWrapper` reduction with full-range luma (no shift-only path) |
| `rgb48le/be_to_yuv420p`, `bgr48le_to_yuv420p`, `rgba64le_to_yuv420p`, `rgb48le_to_yuv444p` | 16-bit packed RGB input (`rgb48ToY/UV*`, `rgb64ToY/UV*`) |
| `yuv444p_to_nv24/nv42`, `yuva444p_to_nv24` | `planarToNv24Wrapper` (alpha dropped) |
| `nv24_to_yuv444p`, `nv42_to_yuv444p` | `nv24ToPlanarWrapper` |
| `nv24_to_yuv420p`, `nv42_to_yuv420p` | `nv24ToYuv420Wrapper` (2x2 chroma box average) |
| `yuv410p_to_yuv420p` | `yvu9ToYv12Wrapper` (`planar2x` chroma upscale) |
| `rgb48le_to_rgb48be`, `rgba64le_to_rgba64be`, `gbrp16be_to_gbrp16le`, `gbrp16le_to_gbrp16be` | `bswap_16bpc` |
| `gbrpf32be_to_gbrpf32le` | `bswap_32bpc` |
| `yuv420p16be_to_yuv420p16le`, `gray16be_to_gray16le` | `planarCopyWrapper` endian swap (upstream's later simple-copy assignment overrides `bswap_16bpc`) |
| `gbrp_to_rgb24/bgr24/rgba/bgra/argb/abgr` | `planarRgbToRgbWrapper` |
| `gbrap_to_rgb24/rgba/bgra` | `planarRgbaToRgbWrapper` |
| `gbrp_to_gbrap`, `gbrap_to_gbrp` | `planarRgbToplanarRgbWrapper` (alpha filled with max) |
| `gbrp16le_to_rgb48le/rgba64le/bgra64le` | `planarRgb16ToRgb16Wrapper` |
| `rgb48le_to_gbrp16le`, `rgba64le_to_gbrp16le` | `Rgb16ToPlanarRgb16Wrapper` |
| `pal8_to_rgb24/rgba/bgra/argb/abgr/bgr24`, `gray8_to_rgba` | `palToRgbWrapper` |
| `pal8_to_gbrp` | `palToGbrpWrapper` |
| `yuv420p10le_to_p010le`, `yuv420p16le_to_p016le` | `planarToP01xWrapper` |
| `yuv420p_to_p010le/p016le` | `planar8ToP01xleWrapper` |
| `bgr24_to_rgb24`, `rgba_to_bgra`, `bgra_to_rgba`, `argb_to_abgr`, `abgr_to_argb`, `rgb24_to_rgb32`, `rgb32_to_rgb24`, `rgb48le_to_bgr48le`, `rgb48le_to_rgba64le`, `rgba64le_to_rgb48le`, `rgb555le_to_rgb24` | `rgbToRgbWrapper` kernels |
| `ayuv64be_to_ayuv64le` | `bswap_16bpc` (packed 4-component 16-bit) |
| `rgb24_to_gbrp`, `rgba_to_gbrap` | `rgbToPlanarRgbWrapper` / `rgbToPlanarRgbaWrapper` |
| `gbrp10le_to_rgb48le`, `rgb48le_to_gbrp10le` | 16-bit planar <-> packed with bit replication (`scale_high`/`scale_low`) |
| `bayer_bggr8_to_rgb24`, `bayer_grbg8_to_rgb24`, `bayer_bggr16le_to_rgb24`, `bayer_gbrg16be_to_rgb48le`, `bayer_bggr8_to_yuv420p` | Bayer wrappers (`bayer_template.c`) |

`rgb24_to_bgr24` is the same `rgbToRgbWrapper` class (`rgb24tobgr24`).

Newer additions (the second wave):

| fixture | path exercised |
| --- | --- |
| `yuv420p_to_{yuyv422,uyvy422,yvyu422}_bicubic`, `yuv444p_to_yuyv422_bicubic`, `yuv420p_to_yuyv422_80x60_{bicubic,bilinear}`, `yuv422p_to_uyvy422_80x60_bicubic`, `yuv420p_to_yvyu422_80x60_bicubic` | packed YUV422 *output* through the general graph (`yuv2422` X/2/1 writers) |
| `yuv420p_to_vyu444`, `yuv444p_to_vyu444`, `vyu444_to_yuv420p`, `vyu444_to_rgb24` | packed VYU444 input/output (`vyuToY/UV`, `yuv2vyu444_*`) |
| `yvyu422_to_yuv420p` | packed YVYU422 input (`yvy2ToUV`) |
| `yuv420p_to_ya8`, `yuva420p_to_ya8` | packed YA8 output (`yuv2ya8_*`; alpha 255 when the source has none) |
| `yuv444p_to_{nv12,nv21}`, `yuv422p_to_nv12`, `yuv420p_to_nv24` | interleaved semi-planar chroma output (`yuv2nv12cX`) |
| `p010le_to_{rgb24,yuv444p}`, `p016le_to_rgb24`, `p010le_to_yuv420p_80x60_bicubic` | P010/P016 as general-graph input (`p01x` readers) |
| `nv24_to_{rgb24,yuv422p}`, `nv42_to_yuv422p` | NV24/NV42 as general-graph input (`nv12/nv21` chroma readers) |
| `x2rgb10le_to_gbrp16le/_gbrp10le`, `x2bgr10le_to_gbrp16le`, `gbrp16le_to_x2rgb10le`, `gbrp10le_to_x2rgb10le` | X2RGB10 <-> planar RGB16 (`packed30togbra10`, `gbr16ptopacked30`) |
| `x2rgb10le_to_rgb48le/_bgr48le`, `x2bgr10le_to_rgb48le`, `x2rgb10le_to_rgba64le/_bgra64le` | `findRgbConvFn` X2RGB10 -> RGB48/RGBA64 kernels |
| `x2rgb10le_to_{yuv420p,yuv444p,rgb24}`, `x2bgr10le_to_{yuv420p,rgb24}`, `x2rgb10le_to_yuv420p_80x60_bicubic` | X2RGB10/X2BGR10 as general-graph input (`rgb30le`/`bgr30le`) |
| `yuv420p_to_x2rgb10le`, `yuv420p_to_x2bgr10le`, `yuv420p_to_x2rgb10le_65x49_bicubic`, `yuv444p_to_x2rgb10le`, `gray8_to_x2rgb10le`, `rgb48le_to_x2rgb10le`, `rgb48le_to_x2bgr10le` | X2RGB10/X2BGR10 as general-graph output (30-bit tables; full and non-full writers) |
| `yuv420p_to_{rgb565le,rgb555le,rgb444le,bgr565le,bgr555le,bgr444le}`, `yuv422p_to_{rgb565le,rgb555le,bgr565le}`, `yuv444p_to_rgb565le`, `gray8_to_rgb565le`, `yuv420p_to_rgb565le_80x60_bicubic` | 15/16/12-bit packed RGB output through the general graph (ordered dithers) |
| `yuv420p_to_{rgb565le,bgr555le,rgb444le}_67x48` | the partial-width tails (`dst_w & 4/2/1`) of the direct dither converters |
| `rgb565le_to_bgr24`, `bgr565le_to_rgb24`, `rgb555le_to_bgr24`, `bgr555le_to_rgb24`, `rgb555le_to_bgr32`, `rgb565le_to_bgr32` | `rgbToRgbWrapper` 15/16-bit kernels |
| `rgb444le_to_bgr444le`, `rgb555le_to_bgr555le`, `rgb565le_to_bgr555le`, `rgb565le_to_bgr565le`, `rgb555le_to_bgr565le`, `rgb555le_to_rgb565le`, `rgb565le_to_rgb555le`, `rgb444le_to_rgb555le` | 15/16-bit <-> 15/16-bit kernels |
| `abgr_to_rgb24`, `rgb24_to_abgr`, `rgb555le_to_bgr32_1` | `ALT32_CORR` pointer adjustments of `rgbToRgbWrapper` (`*_1` formats) |
| `ya8_to_rgba`, `ya8_to_bgra`, `ya8_to_rgb24`, `ya8_to_rgba_80x60_bicubic` | YA8 through the general graph (luma = even bytes, alpha = odd bytes) |

Newer additions (the third wave - planar RGB output, packed-RGB alpha input,
16-bit big-endian packed RGB input and the 8/4/48-bit direct converters):

| fixture | path exercised |
| --- | --- |
| `ya8_to_gbrp/gbrap`, `gray8_to_gbrp`, `yuv420p_to_gbrp`, `yuva420p_to_gbrp`, `yuv420p16le_to_gbrp`, `x2rgb10le_to_gbrp`, `rgb48le/be_to_gbrp`, `rgb565be_to_gbrp`, `p010le_to_gbrp`, `yuv444p_to_gbrp_37x23_bicubic`, `yuv420p_to_gbrp_{80x60_bicubic,80x60_fastbilin,37x23_bicubic}`, `yuv422p_to_gbrp`, `yuv420p_to_gbrp_37x24`, `yuv422p_to_gbrp_37x24` | `yuv2gbrp_full_X_c`: planar RGB output of the general graph (G/B/R plane order, 8-bit) |
| `yuv420p_to_gbrap`, `yuva420p_to_gbrap`, `yuv420p_to_gbrp10le/12le/14be/16le/16be`, `yuv420p_to_gbrp16le_80x60_bicubic`, `yuv420p_to_gbrp16be_80x60_bicubic`, `yuv420p_to_gbrp10msble`, `yuv420p_to_gbrp10msble_80x60_bicubic` | planar RGB output at 9-16 bit and the MSB variants (`yuv2gbrpmsb_full_X_c`), both endiannesses |
| `yuva420p16le_to_gbrap16le`, `yuva420p_to_gbrap12be` | `yuv2gbrp16_full_X_c` (16-bit) and the 9-14-bit alpha path of `yuv2gbrp_full_X_c` |
| `rgba_to_yuva420p`, `bgra_to_yuva420p`, `rgba64le/be_to_yuva420p`, `rgba64le_to_gbrap`, `rgba_to_gbrap16le`, `rgba64le_to_gbrap16le`, `rgba64be_to_gbrap16be` | packed-RGB alpha input to an alpha destination (`rgbaToA_c`, `rgba64leToA_c`, `rgba64beToA_c`) |
| `rgba/bgra/argb/abgr_alpha_to_yuva420p`, `rgba64le_alpha_to_gbrap16le`, `rgba64be_alpha_to_gbrap16be`, `rgba_alpha_to_gbrap16le` | same paths with a non-constant alpha ramp in the source (see Generation) |
| `argb_to_yuv420p/yuv444p/yuva420p`, `abgr_to_yuv420p/yuva420p` | ARGB/ABGR as general-graph input (`rgb32`/`bgr32` parameter blocks with `shp = 8`) and `abgrToA_c` alpha |
| `rgb565be/bgr565be/rgb555be/bgr555be/rgb444be/bgr444be_to_yuv420p` | big-endian 15/16/12-bit packed RGB input (`rgb16be`/`bgr16be`/... readers) |
| `yuv420p_to_rgb8/bgr8/rgb4/bgr4/rgb4_byte/bgr4_byte`, `yuv422p_to_rgb8/rgb4` | `yuv2rgb_c_8_ordered_dither`, `..._4_ordered_dither`, `..._4b_ordered_dither` (`ff_dither_8x8_32/73/220`) |
| `yuv420p_to_rgb48le/rgb48be/bgr48le`, `yuv422p_to_rgb48le`, `yuv420p_to_rgb48le_37x24` | `yuv2rgb_c_48` / `yuv2rgb_c_bgr48` / `yuv422p_rgb48_c` (`PUTRGB48`/`PUTBGR48`) |
| `yuv420p_to_gbrp` (unscaled), `yuv422p_to_gbrp` (unscaled) | `yuv420p_gbrp_c` / `yuv422p_gbrp_c` (`PUTGBRP` direct converters) |
| `rgb48le_to_gbrp12le`, `rgba64le_to_gbrp9le`, `gbrp14le_to_rgb48le` | `Rgb16ToPlanarRgb16Wrapper` / `planarRgb16ToRgb16Wrapper` for the gbrp9/12/14 destinations (format ids 134-137) |
| `yuv444p_to_yuv420p` | full-resolution chroma through the vertical scaler |

Newer additions (the fourth wave - planar RGB(A) input to the general graph
and the fully-written partial dither tails):

| fixture | path exercised |
| --- | --- |
| `gbrp_to_yuv420p/422p/444p`, `gbrap_to_yuv420p/422p/444p` | 8-bit planar RGB(A) as general-graph input (`planar_rgb_to_y`, `planar_rgb_to_uv`) |
| `gbrp_to_yuv420p_65x49`, `gbrp_to_yuv422p_65x49` | odd source width: the chroma drop condition requires an even width, so the full-width `planar_rgb_to_uv` reader is used |
| `gbrp_to_yuv420p_80x60_{bicubic,fastbilin,bilinear}`, `gbrp_to_yuv422p_80x60_bicubic`, `gbrp_to_yuv444p_37x24_bicubic`, `gbrp_to_yuv420p_37x23_bicubic`, `gbrp_to_yuv420p_32x24_bicubic` | scaled planar-RGB input; `32x24` and `37x23` hit `chrSrcHSubSample = 1` (`gbr24pToUV_half_c`), `80x60`/`128x96` keep full-width chroma |
| `gbrp_to_yuv420p_128x96_bicubic` | 4:2:0 destination with an upscaled chroma source (hsub stays 0) |
| `gbrap_to_yuva420p`, `gbrap_alpha_to_yuva420p`, `gbrap_alpha_to_yuva420p_37x23_bicubic`, `gbrap_alpha_to_rgba_80x60_bicubic` | `planar_rgb_to_a` alpha input (the `alpha` fixtures use a non-constant alpha ramp) |
| `gbrp_to_rgb565le`, `gbrp_to_rgb24_80x60_bicubic`, `gbrp_to_rgb24_37x23_bicubic`, `gbrp_to_rgb24_32x24_bicubic`, `gbrp_to_rgba_80x60_bicubic`, `gbrp_to_gray8` | planar-RGB input to packed-RGB / gray destinations (full-chroma `yuv2packedX` writers) |
| `gbrp_to_yuv420p16le`, `gbrp_to_gray16le`, `gbrap_alpha_to_yuva420p16le` | planar-RGB input with a 16-bit destination: the 19-bit intermediate (`hScale16To19_c`, `dstBpc > 14`) |
| `yuv420p_to_{rgb8,bgr8,rgb4,bgr4,rgb4_byte,bgr4_byte,rgb565le,bgr555le,rgb444le}_66x48`, `yuv422p_to_rgb8_66x48` | the `dst_w % 8 == 2` tail of the direct dither converters - the only non-multiple-of-8 remainder whose tail is fully written |

Newer additions (the fifth wave - 9-16-bit planar RGB(A) input and the
general-graph planar YUV output at 9-14 bit):

| fixture | path exercised |
| --- | --- |
| `gbrp9le/9be/10le/10be/12le/14le/14be/16le_to_yuv420p`, `gbrp16be_to_yuv444p`, `gbrp12be_to_yuv422p`, `gbrp14le_to_yuv444p` | 9-16-bit planar RGB input (`planar_rgb16_s16_to_y/_uv`), little and big endian, every supported depth (9/10/12/14/16) |
| `gbrp10msble/10msbbe_to_yuv420p`, `gbrp12msble/12msbbe_to_yuv444p`, `gbrp10msble_to_yuv420p_80x60_bicubic` | MSB variants (`planar_rgb16_s10/s12_to_y/_uv`, samples read from the high bits) |
| `gbrap10le/14le/16le_to_yuv420p`, `gbrap16be/12be/12le/14be_to_yuva420p` | 9-16-bit planar RGB(A) input with the alpha reader (`planar_rgb16_s16_to_a`); the `yuva420p` destinations use a non-constant alpha ramp |
| `gbrpf32le_to_yuv420p`, `gbrpf32be_to_yuv420p_37x23_bicubic`, `gbrpf32be_to_yuv444p`, `gbrapf32le/be_to_yuva420p` | float planar RGB(A) input (`planar_rgbf32_to_y/_uv/_a`, `lrintf` rounding) |
| `gbrp10le_to_yuv420p_80x60_bicubic`, `gbrp16be_to_yuv420p_80x60_bicubic`, `gbrapf32le_to_yuva420p10le_80x60_bicubic` | high-depth planar RGB(A) input, scaled |
| `gbrp10le_to_rgb24`, `gbrap10le_to_rgba` | high-depth planar RGB(A) input to packed RGB output (full-chroma X writer) |
| `gbrpf32le_to_gbrp16le`, `gbrpf32le_to_yuv420p16le_80x60_bicubic`, `gbrp9le_to_yuv420p16le_80x60_bicubic` | float / 9-bit input with a 16-bit destination (19-bit intermediate, `hScale16To19_c`) |
| `yuv420p_to_yuv420p{9le,10le,12le,14le}_80x60_bicubic`, `yuv420p_to_yuv420p{9be,10be,12be,16be}_80x60_bicubic`, `yuv420p_to_yuv420p{9le,10le}_37x23_bicubic` | general-graph planar YUV output at 9-14 bit (`yuv2plane1/X_10_c_template`) and the big-endian 16-bit writer, both endiannesses |
| `yuv420p_to_yuv422p10le/12le_80x60_bicubic`, `yuv420p_to_yuv444p14le_80x60_bicubic`, `yuv444p_to_yuv444p10le_80x60_bicubic` | 9-14-bit output for 4:2:2 / 4:4:4 destinations |
| `yuv420p_to_gray10le/gray14le_80x60_bicubic` | 9-14-bit gray output with range conversion (limited -> full) |
| `yuv420p10le_to_yuv422p12le_80x60_bicubic`, `yuv420p16le_to_yuv420p10le_80x60_bicubic` | high-depth source to 9-14-bit output |
| `yuva420p_to_yuva420p10le/16le_80x60_bicubic`, `yuv420p_to_yuva420p10le_80x60_bicubic`, `gbrap16le/10le_to_yuva420p10le_80x60_bicubic`, `gbrapf32le_to_yuva420p10le_80x60_bicubic` | 9-14-bit output with the alpha plane (`yuv420p_to_yuva420p10le` exercises the maximum-value alpha fill) |
| `gbrp10le_to_yuv420p10le/16le_80x60_bicubic`, `rgb24_to_yuv420p10le_80x60_bicubic`, `rgb24_to_yuv444p10le` | combined high-depth input and 9-14-bit output |

Newer additions (the sixth wave - MSB planar YUV and 9-16-bit semi-planar
output):

| fixture | path exercised |
| --- | --- |
| `yuv444p_to_yuv444p10msble_80x48`, `yuv444p_to_yuv444p10msbbe_80x48` | `yuv2msbplane1_10` (LE/BE) |
| `yuv420p_to_yuv444p{10,12}msb{le,be}_80x60_bicubic`, `yuv420p_to_yuv444p12msble_37x23_bicubic` | `yuv2msbplaneX_10/12` (LE/BE, odd width/height) |
| `yuv420p_to_p010le_80x48`, `yuv420p_to_p010be_80x60_bicubic`, `yuv422p_to_p010le_80x60_bicubic`, `yuv420p10le_to_p010le_80x60_bicubic` | `yuv2p010l1/lX/cX` (P010 semi-planar, LE/BE, 8- and 10-bit sources) |
| `yuv420p_to_p012le_80x60_bicubic`, `yuv420p_to_p012be_80x48` | `yuv2p012l1/lX/cX` |
| `yuv420p_to_nv20le_80x60_bicubic`, `yuv422p_to_nv20be_80x48` | `yuv2nv20l1/lX/cX` (10 bits in the low bits of 16-bit words) |
| `yuv420p_to_p016le_80x60_bicubic`, `yuv420p_to_p016be_80x48`, `yuv422p_to_p016le_80x48` | `yuv2plane1/X_16` + `yuv2nv12cX_16` (P016, LE/BE) |
| `yuv444p_to_p410le_80x60_bicubic`, `yuv422p_to_p210le_80x48`, `yuv422p_to_p216le_80x60_bicubic` | the same P01x/16-bit writers for 4:4:4 and 4:2:2 semi-planar destinations |

Newer additions (the seventh wave - float gray output and the 16-bit packed
YUV destinations):

| fixture | path exercised |
| --- | --- |
| `yuv420p_to_grayf32le/be`, `yuv420p_to_grayf32le_80x60_bicubic`, `yuv420p16le_to_grayf32le_80x60_bicubic` | float gray output (`yuv2plane1_float_c`, `yuv2planeX_float_c`; LE native, BE byte-swapped). Range conversion is skipped for 32-bit destinations like upstream's `dstBpc < 32` guard |
| `gray8_to_grayf32le`, `grayf32le_to_gray8` | `uint_y_to_float_y_wrapper` / `float_y_to_uint_y_wrapper` (unscaled float gray, `uint2float_lut`, `lrintf` rounding) |
| `yuv420p_to_ya16le`, `yuv420p_to_ya16be_80x60_bicubic`, `yuv420p_to_ya16le_128x96_fastbilin`, `yuv420p_to_ya16le_80x60_fastbilin`, `yuv420p_to_ya16le_37x23_fastbilin`, `yuv420p_to_ya16le_128x96_bilinear`, `yuva420p_to_ya16le` | the YA16 writers (`yuv2ya16_{1,2,X}_c`, LE/BE; the fast-bilinear 2x cases hit the `_2` two-tap template) |
| `yuv420p_to_y210le/y212le/y216le`, `yuv422p_to_y210le_80x60_bicubic` | `yuv2y2xx_wrapper` (Y210/Y212) and `yuv2y216le_X_c` |
| `yuv420p_to_xv30le`, `yuv420p_to_v30xle`, `yuv420p_to_xv36le/be`, `yuv420p_to_xv36le_80x60_bicubic` | `yuv2v30_X_c_template` (shift 0 and 2) and `yuv2xv36_X_c` (LE/BE) |
| `yuv420p_to_xv48le/be`, `yuva420p_to_xv48le`, `yuv420p_to_ayuv64le/be`, `yuva420p_to_ayuv64le`, `yuv420p_to_ayuv64le_80x60_bicubic` | `yuv2ayuv64_X_c` (AYUV64 and XV48, LE/BE, alpha source) |

Newer additions (the eighth wave - the 8-bit AYUV family and monochrome
destinations, plus half-float planar RGB(A) input):

| fixture | path exercised |
| --- | --- |
| `yuv420p_to_ayuv`, `yuv420p_to_vuya`, `yuv420p_to_vuyx`, `yuv420p_to_uyva` | the 8-bit AYUV family destinations with the 1-tap `yuv2ayuv_1_c_template` (`A = 255` when the source has no alpha; VUYX drops alpha) |
| `yuva420p_to_ayuv`, `yuva420p_to_vuya`, `yuva420p_to_vuyx`, `yuva420p_to_uyva` | the same writers with an alpha source (VUYX still writes 255 because its descriptor has no alpha flag) |
| `yuv444p_to_ayuv`, `yuv420p_to_ayuv_80x60_bicubic`, `yuva420p_to_ayuv_80x60_bicubic`, `yuv420p_to_ayuv_128x96_bilinear` | AYUV through the full-chroma and X writers, and the 2-tap `yuv2ayuv_2_c_template` |
| `yuv420p_to_ayuv_128x96_fastbilin` | AYUV with `SWS_FAST_BILINEAR` (also hits the 1/2-tap chroma branch of the writers) |
| `yuv420p_to_vuya_37x23_bicubic`, `yuv420p_to_uyva_80x60_bicubic`, `yuv420p_to_vuyx_80x60_bicubic` | odd-width and scaled AYUV-family outputs |
| `yuv420p_to_monow`, `yuv420p_to_monob`, `yuv444p_to_monow`, `rgb24_to_monow` | general-graph monochrome output (`yuv2mono_{1,X}_c_template`, `ff_dither_8x8_220`, threshold 234; MONOWHITE inverts the bits) |
| `yuv420p_to_monow_80x60_bicubic`, `yuv420p_to_monob_80x60_bilinear`, `yuv420p_to_monow_128x96_fastbilin` | scaled monochrome: the X writer and the 2-tap `yuv2mono_2_c_template` |
| `yuv420p_to_monob`, `yuv422p_to_monob`, `yuva420p_to_monob` (direct) | MONOBLACK through `ff_yuv2rgb_get_func_ptr` -> `yuv2rgb_c_1_ordered_dither` (the only mono format the direct RGB table path lists; MONOWHITE falls to the general graph) |
| `gbrpf16le_to_yuv420p`, `gbrpf16be_to_yuv420p`, `gbrapf16le_to_yuva420p`, `gbrapf16be_to_yuva420p`, `gbrapf16le_to_yuv420p`, `gbrpf16le_to_yuv444p` | half-float planar RGB(A) input (`planar_rgbf16_to_y/_uv/_a`, `half2float` tables), LE/BE, alpha and non-alpha, 4:2:0/4:4:4 |
| `gbrpf16be_to_yuv420p_37x23_bicubic`, `gbrpf16le_to_yuv420p_80x60_bicubic`, `gbrapf16be_to_yuva420p_80x60_bicubic` | scaled half-float planar input through the 15-bit hscale path |
| `gbrpf16le_to_gbrp16le`, `gbrpf16le_to_yuv420p16le` | half-float planar input with a 16-bit destination (19-bit hscale path) |
| `gbrpf16le_to_rgb24`, `gbrpf16be_to_rgb24`, `gbrapf16le_to_rgba` | half-float planar RGB(A) input to packed RGB(A) output |

Newer additions (the ninth wave - the remaining `output.c` writers and the
high-depth semi-planar input families):

| fixture | path exercised |
| --- | --- |
| `yuv420p_to_gbrpf32le/be`, `yuv420p_to_gbrapf32le/be`, `yuva420p_alpha_to_gbrapf32le`, `yuv420p_to_gbrpf32le_80x60_bicubic`, `yuv420p_to_gbrapf32be_80x60_bicubic`, `yuva420p_alpha_to_gbrapf32be_37x23_bicubic` | `yuv2gbrpf32_full_X_c`: 32-bit float planar RGB(A) output, LE/BE, alpha fill (1.0f) vs alpha source, scaled/odd |
| `yuv420p_to_rgb48le/be_80x60_bicubic`, `yuv420p_to_bgr48le/be_80x60_bicubic`, `yuv420p_to_rgba64le/be_80x60_bicubic`, `yuv420p_to_bgra64le/be_80x60_bicubic`, `yuva420p_alpha_to_rgba64le_80x60_bicubic` | `yuv2rgba64_X_c_template`: 16-bit packed RGB48/BGR48/RGBA64/BGRA64 output through the general graph, LE/BE, with and without alpha |
| `yuv420p_to_rgb48le_37x23_bicubic`, `yuv420p_to_rgba64be_37x23_bicubic`, `yuva420p_alpha_to_rgba64le_37x23_bicubic` | `yuv2rgba64_full_X_c_template` (odd width forces `SWS_FULL_CHR_H_INT`) |
| `yuv420p_to_rgb48le_66x48_bilinear`, `yuva420p_alpha_to_rgba64le_66x48_fastbilin` | `yuv2rgba64_1_c_template` (1-tap luma, 2-tap chroma, non-full) |
| `yuv420p_to_rgb48le_67x96_bilinear`, `yuva420p_alpha_to_rgba64le_67x96_bilinear` | `yuv2rgba64_full_2_c_template` (odd full output, 2-tap luma+chroma) |
| `yuv420p_to_rgb48le_67x48_fastbilin`, `yuv420p_to_rgba64le_67x48_bilinear`, `yuva420p_alpha_to_rgba64le_67x48_bilinear` | `yuv2rgba64_full_1_c_template` with `uvalpha != 0` (the unsigned `>> 14` quirk) |
| `yuv420p_to_argb_80x60_bicubic`, `yuv420p_to_abgr_80x60_bicubic`, `yuva420p_alpha_to_argb/abgr_80x60_bicubic` | `yuv2rgb_X_c_template` for ARGB/ABGR (alpha at bit 0), non-full |
| `yuv420p_to_argb/abgr_67x48_fastbilin/bilinear`, `yuv420p_to_argb_37x23_bicubic`, `yuv420p_to_abgr_37x23_bicubic`, `yuva420p_alpha_to_argb_37x23_bicubic` | ARGB/ABGR full-chroma writers (`yuv2rgb_full_*`) |
| `yuv420p_to_rgb565be`, `yuv420p_to_bgr444be` | same-size 15/16/12-bit big-endian destinations; `ff_yuv2rgb_get_func_ptr` only lists native-endian RGB444/BGR444, so 12-bit BE uses the general graph |
| `yuv420p_to_rgb565be/bgr565be/rgb555be/bgr555be/rgb444be/bgr444be_80x60_bicubic`, `yuv420p_to_rgb565be_80x60_fastbilin`, `yuv420p_to_bgr555be_128x96_bilinear` | big-endian 15/16/12-bit destinations through the general graph (byte-swapped table entries) |
| `yuv420p_to_rgb8/bgr8/rgb4/bgr4/rgb4_byte/bgr4_byte_80x60_bicubic` | 8/4-bit pseudo-RGB outputs through the general graph (`yuv2rgb8_*`, `yuv2rgb4_*`, `yuv2rgb4b_*`, non-full ordered dithers) |
| `yuv420p_to_rgb8_67x48_bicubic`, `yuv420p_to_bgr8_67x48_bicubic`, `yuv420p_to_rgb4_byte/bgr4_byte_67x48_bicubic`, `yuva420p_alpha_to_rgb8_67x48_bicubic` | odd width forces full chroma; the full pseudo-RGB writers run the error-diffusion dither (`yuv2rgb_write_full`, `SWS_DITHER_ED`) |
| `yuv420p_to_rgb8_66x48_bilinear`, `yuv420p_to_bgr8_80x60_bilinear`, `yuv420p_to_rgb4_66x48_fastbilin`, `yuv420p_to_rgb4_byte_66x48_bilinear`, `yuv420p_to_bgr4_byte_80x60_bilinear` | 8/4-bit outputs through the 1/2-tap packed writers |
| `p010be/p012le/p012be/p016be/p210le/p210be/p212le/p212be/p216le/p216be/p410le/p410be/p412le/p412be/p416le/p416be/nv20le/nv20be/nv16_to_yuv420p` | 16-bit semi-planar inputs: `p010LE/BEToY/UV_c`, `p012LE/BEToY/UV_c`, `p016LE/BEToY/UV_c`; P210/P212/P216/P410/P412/P416 share those readers; NV20 LE/BE (`shift = 0`) and NV16 (`nv12ToUV_c`) |
| `p010be_to_yuv420p_80x60_bicubic`, `p012be_to_rgb24`, `p210le_to_yuv422p`, `p410le_to_yuv444p`, `nv16_to_rgb24`, `nv20le_to_rgb24`, `p416be_to_yuv444p` | semi-planar inputs scaled or converted to other planar/packed destinations |
| `yuv420p_to_0rgb/rgb0/0bgr/bgr0`, `yuv420p_to_0rgb_80x60_bicubic`, `yuv420p_to_0bgr_37x23_bicubic`, `yuva420p_alpha_to_rgb0_80x60_bicubic` | `0rgb`/`rgb0`/`0bgr`/`bgr0` destinations: FFmpeg 9.1's conversion graph treats them as the matching ARGB/RGBA/ABGR/BGRA layout (the X byte carries alpha when the source has alpha, otherwise 255) |
| `yuva420p_alpha_to_argb`, `yuva420p_alpha_to_abgr` | direct 32-bit `yuva2argb_c` / `yuva2rgba_c` alpha placement for the `_1` layouts (alpha at bit 0) |

Newer additions (the tenth wave - the packed YUV input family and the packed
float RGB inputs):

| fixture | path exercised |
| --- | --- |
| `ayuv/vuya/vuyx/uyva_to_yuv420p`, `ayuv/vuya/uyva_to_rgb24`, `vuyx_to_rgba` | the 8-bit packed AYUV family luma/chroma readers (`read_ayuv_*`, `read_vuyx_*`, `read_uyva_*`) through the 8-bit hscale kernels |
| `ayuv_alpha_to_yuva420p`, `vuya_alpha_to_yuva420p`, `uyva_alpha_to_yuva420p` | the 8-bit packed alpha readers (`read_ayuv_A_c`, `read_vuya_A_c`) into an alpha destination |
| `ayuv_to_yuv420p_80x60_bicubic`, `ayuv_to_yuv420p_80x60_fastbilin`, `ayuv_to_yuv420p16le_80x60_bicubic` | 8-bit packed input scaled (X hscale), fast-bilinear (`hyscale_fast`/`hcscale_fast`) and 19-bit destination (`hScale8To19`) |
| `ayuv64le/be_to_yuv420p`, `ayuv64le_to_rgb24`, `ayuv64le_to_rgba`, `ayuv64le_to_yuv420p_37x23_bicubic`, `ayuv64le_to_yuv420p16le_80x60_bicubic` | AYUV64 LE/BE luma/chroma readers (`read_ayuv64*_Y/_UV`), 16-bit hscale, scaled X path and 19-bit destination |
| `ayuv64le/be_alpha_to_yuva420p` | AYUV64 alpha reader (`read_ayuv64*_A_c`) |
| `xv30le_to_yuv420p`, `v30xle_to_yuv420p`, `xv30le_to_yuv420p_80x60_bicubic`, `v30xle_to_rgb24` | XV30LE/V30XLE 10-bit bitfield readers (`read_xv30le_*`, `read_v30xle_*`) |
| `xv36le/be_to_yuv420p`, `xv36le_to_yuv420p_80x60_bicubic` | XV36LE/BE 12-bit readers (`read_xv36*_*`, 16-bit word `>> 4`) |
| `xv48le/be_to_yuv420p`, `xv48be_to_rgb24` | XV48LE/BE readers (`read_xv48*_*`, U/V at offsets 0/4) |
| `y210le_to_yuv420p`, `y212le_to_yuv420p`, `y216le_to_yuv420p`, `y210le_to_yuv422p`, `y210le_to_yuv422p_80x60_bicubic`, `y212le_to_rgb24`, `y216le_to_yuv420p_80x60_bicubic` | Y210/Y212/Y216 4:2:2 packed readers (`y21xle_wrapper`, luma at 4-byte stride, U/V at 8-byte stride) |
| `rgbf32le/be_to_yuv420p`, `rgbf32le_to_yuv444p`, `rgbf32be_to_yuv444p`, `rgbf32le_to_rgb24`, `rgbf32le_to_yuv420p_80x60_bicubic`, `rgbf32le_to_yuv420p16le_80x60_bicubic` | packed RGBF32 LE/BE luma and full/half chroma readers (`rgbf32*_to_y/_uv[_half]_c`) |
| `rgbf16le/be_to_yuv420p`, `rgbf16le_to_yuv444p`, `rgbf16be_to_yuv444p`, `rgbf16le_to_rgba`, `rgbf16le_to_yuv420p_37x23_bicubic` | packed RGBF16 LE/BE readers (`rgbf16*ToY/UV[_half]_c`) |
| `rgbaf16le_to_yuv420p`, `rgbaf16le/be_to_yuva420p`, `rgbaf16be_to_yuv444p`, `rgbaf16le_to_rgba_80x60_bicubic`, `rgbaf16le_to_yuva420p10le_80x60_bicubic` | packed RGBAF16 LE/BE readers including the alpha reader (`rgbaf16*ToA_c`) and 19-bit destination |

## Limits

* Planar RGB(A) as general-graph *input* is ported for 8-bit GBRP/GBRAP
  (`planar_rgb_to_y/_uv/_a` and, with `chrSrcHSubSample = 1`,
  `gbr24pToUV_half_c`), for 9-16-bit integer GBRP/GBRAP including the MSB
  variants (`planar_rgb16_s16/s10/s12_to_y/_uv`, `planar_rgb16_s16_to_a`),
  for GBRP/GBRAP float32 (`planar_rgbf32_to_y/_uv/_a`) and for GBRP/GBRAP
  half-float (`planar_rgbf16_to_y/_uv/_a` with the `ff_init_half2float_tables`
  / `half2float` conversion).
* 32-bit integer planar RGB (`gbrap32le`/`gbrap32be`) is not supported by
  FFmpeg release/9.1 itself: `input.c` and `output.c` have no GBRAP32 cases,
  `ffmpeg -pix_fmts` marks both as neither input nor output, and the system
  ffmpeg fails with "Function not implemented". This crate therefore rejects
  GBRAP32LE/BE in both directions with `AVERROR(EINVAL)`; there is no oracle
  fixture to generate. GBRPF16 is input-only upstream as well (no output
  writer in output.c), so GBRPF16/GBRAPF16 destinations are rejected too.
* Every output writer selected by `ff_sws_init_output_funcs` is now ported:
  planar YUV/gray (8-14, 16, float gray), MSB planar, P01x/NV20 semi-planar,
  the 8-bit AYUV/VUYA/VUYX/UYVA family, packed YUYV/YVYU/UYVY/VYU444/YA8,
  the 16-bit packed YUV destinations (Y210/Y212/Y216, XV30/V30X, XV36,
  XV48, AYUV64, YA16), MONO, the 32-bit/24-bit/15/16/12-bit/8/4-bit packed
  RGB writers (including ARGB/ABGR and BE 15/16/12-bit), the 16-bit packed
  RGB48/BGR48/RGBA64/BGRA64 writers (full and 1/2/X taps) and the planar
  RGB(A) writers (8-16 bit, MSB and float32), plus the `0rgb`/`rgb0`/
  `0bgr`/`bgr0` aliases of the 32-bit packed RGB layouts. The `xyz12le`/
  `xyz12be` conversions are implemented by FFmpeg 9.1's new graph/ops
  format-conversion layer (`format.c`/`ops.c`, with the RGB48<->XYZ12
  matrix/gamma tables in `swscale.c`), not in output.c, and are not ported
  here.
* Packed YUV inputs are now ported for every `input.c` reader: the 8-bit
  AYUV/VUYA/VUYX/UYVA family, XV30LE/V30XLE, XV36LE/BE, XV48LE/BE,
  AYUV64LE/BE and Y210LE/Y212LE/Y216LE, alongside the pre-existing
  YUYV422/YVYU422/UYVY422/VYU444/YA8 and semi-planar families. Packed float
  RGB inputs are ported for RGBF32LE/BE, RGBF16LE/BE and RGBAF16LE/BE
  (full/half chroma and alpha readers). RGBAF32 has no reader in
  `input.c` and is rejected as an input; RGBF16/RGBAF16/RGBF32 remain
  input-only (no `output.c` writer).
* The shared `rustmpeg-util` descriptor table has zero component depths for
  RGB565BE/BGR565BE/RGB555BE/BGR555BE/RGB444BE/BGR444BE; `fmt::bits_per_pixel`
  reports the upstream packed sizes (16/15/12) directly so the yuv2rgb tables
  and direct-dither routing match upstream.
* `ff_yuv2rgb_get_func_ptr` lists the native-endian `AV_PIX_FMT_RGB444` /
  `AV_PIX_FMT_BGR444` aliases, so only RGB444LE/BGR444LE use the direct
  12-bit dither converter; the BE variants go through the general graph
  (`yuv2rgb12_*`).
* `yuv2rgba64_full_1_c_template` computes U/V in unsigned arithmetic before
  `>> 14` (unlike every other 16-bit template, which casts to `(int)`
  first), so for U/V below 128 the shift is logical rather than arithmetic.
  The port reproduces this literally; the odd-width fast-bilinear/bilinear
  fixtures hit it.
* The half-float readers use the table-driven `half2float` algorithm of
  `libavutil/half2float.c` folded into equivalent bit operations; denormals,
  signed zero, infinities and NaN payloads match the tables. FFmpeg 9.1 has no
  `gbrpf16` output, so the fixture sources were narrowed from `gbrpf32` with
  numpy.
* The partial-width tails of the 8/4-bit ordered-dither direct converters
  (`yuv2rgb_c_{8,4,4b}_ordered_dither`) are not oracle-comparable when
  `dst_w % 8` is 4 or 6 (8/4b converters) or any odd remainder (packed 4-bit,
  whose last low nibble is never written): upstream's tail blocks leave bytes
  unwritten, so the reference contains leftover heap content. Odd widths
  additionally force full-chroma interpolation and select a different output
  path for some targets. Fixtures cover multiples of 8 and the fully-written
  `dst_w % 8 == 2` tail.
* Planar YUV output is ported for 8, 9-14 and 16 bit, both endiannesses,
  through the general graph (`yuv2plane1/X_10_c_template`,
  `yuv2plane1/X_16_c_template`), including the 9-16-bit semi-planar
  destinations (`yuv2p01xl1/lX/cX` for P010/P012/NV20/P210/P410/...,
  `yuv2nv12cX_16` for P016/P216/P416) and the MSB-style planar YUV writers
  (`yuv2msbplane1/X` for yuv444p10msb/12msb). Float gray output
  (`yuv2plane1/X_float_c` for grayf32le/be) is ported as well, together with
  every packed-YUV destination selected by `ff_sws_init_output_funcs`: the
  8-bit AYUV/VUYA/VUYX/UYVA family (`yuv2ayuv_*/yuv2vuyX_*/yuv2uyva_*`)
  and the 16-bit destinations (Y210/Y212/Y216, XV30/V30X, XV36/XV48,
  AYUV64, YA16).
* MONOWHITE/MONOBLACK destinations are ported for the ordered-dither path
  (`yuv2mono_{1,2,X}_c_template` with `ff_dither_8x8_220`, threshold 234).
  The unscaled YUV420P/YUV422P/YUVA420P -> MONOBLACK pair goes through
  `ff_yuv2rgb_get_func_ptr` -> `yuv2rgb_c_1_ordered_dither` (upstream lists
  only MONOBLACK there), while MONOWHITE and all scaled mono conversions use
  the general graph. The error-diffusion dither branch of the monochrome
  writers is unreachable through this crate's public API (`Sws::dither` is
  always `Auto`; the packed pseudo-RGB full-chroma writers do select
  `SWS_DITHER_ED` from `Auto`, as upstream's `utils.c` does). Widths that are
  not a multiple of 8 for the monochrome writers read row padding upstream;
  fixtures use multiples of 8.
* `grayf32` destinations go through the general graph's float writers; the
  32-bit destination also disables range conversion (`dstBpc < 32` guard).
  `gray8 <-> grayf32` same-size conversions are the unscaled
  `uint_y_to_float_y_wrapper` / `float_y_to_uint_y_wrapper`.
* The float writers follow the upstream templates, which use
  `HAVE_BIGENDIAN` for the "native" variant: on this little-endian host
  `grayf32le` is native and `grayf32be` byte-swapped.
* The YA8 kernels inside `palToRgbWrapper`/`palToGbrpWrapper` are
  unreachable in 9.1 (`usePal` does not list YA8); YA8 is handled by the
  general graph instead, with fixtures above.
* Odd-width packed YUV output is not oracle-comparable: upstream's last
  pixel pair reads an uninitialized padding luma sample (the 8-bit
  `yuv2422` writers and Y210/Y212/Y216). This crate clamps such reads to
  the row; fixtures use even widths. Odd widths additionally force
  full-chroma interpolation and select a different output path for some
  targets. The YA16, XV30/V30X, XV36, XV48 and AYUV64 writers are
  per-pixel (or read exactly `dstW` samples) and width-independent.
* The 16-bit packed YUV writers are selected only as `yuv2packedX`
  upstream (except YA16, which has 1/2/X variants), so the general graph
  always takes the X path for them even when both filters are 1-tap.
  XV30BE/Y210BE/Y212BE/Y216BE have no writer in 9.1 (only the LE variants
  are installed) and are rejected.
* Bayer -> RGB24/RGB48(LE)/YUV420P is ported for whole slices. References
  are generated with `-filter_threads 1`: when the graph runs
  multi-threaded upstream slices at `dst_slice_align` (2 for Bayer, 4 for
  yvu9), and the Bayer first/last-row edge handling then changes the output.
* Same-size 16-bit endian swaps of planar YUV formats go through
  `planarCopyWrapper`; upstream also ends there because the simple-copy
  assignment comes after `bswap_16bpc` in `ff_get_unscaled_swscale`.
  `bswap_16bpc`/`bswap_32bpc` fixtures cover packed RGB, GBRP and GBRPF32.
* Cross-endian 16-bit conversions that take the `rgbToRgbWrapper` slow path
  with `src_bswap`/`dst_bswap` only swap `src_w` samples per row upstream
  (not the full row), so they are not deterministic and have no fixtures.
* The `yuv420p -> yuyv422/uyvy422` references are generated with
  `-filter_threads 1`: upstream's unscaled packed writer is not slice-safe
  (multi-threaded output differs by a few chroma bytes at slice boundaries),
  and this crate is single-threaded.
* `rgbToRgbWrapper` kernels whose selection needs `SWS_FAST_BILINEAR`/
  `SWS_POINT` (dithered 24/32 -> 15/16-bit conversions) are covered by the
  dispatch unit test only: the 9.1 CLI oracle produces the same output for
  every `-sws_flags`, i.e. it never runs the wrapper for those pairs.

## New graph API tests

The `libswscale/format.c` / `graph.c` / `swscale_internal.h` ports
(`src/format.rs`, `src/graph.rs`, `src/internal.rs`) do not add conversion
fixtures: they are exercised against the same matrix by two extra tests in
`tests/oracle_swscale.rs`:

* `oracle_graph_byte_exact` - builds an `SwsGraph` for every fixture
  (`ff_sws_graph_reinit` + `ff_sws_graph_run`) and compares the output with
  the same `.ref` reference. The graph's legacy backend drives the same
  conversion engine as `sws_scale_frame`, so all 677 fixtures must be
  byte-exact through the graph API as well.
* `graph_format_support_predicates` - checks
  `sws_isSupportedInput` / `sws_isSupportedOutput` /
  `sws_isSupportedEndiannessConversion` against the upstream
  `legacy_format_entries[]` table for a representative set of formats
  (including the input-only Bayer/GBRPF16/RGBF16 families and the
  endianness-conversion-capable RGBA64/BGRA64/XYZ12 families).

The pure format/graph helpers (`ff_fmt_from_pixfmt`, `ff_infer_colors`,
`ff_infer_chroma_loc`, `ff_sws_chroma_pos`, `ff_test_fmt`, `sws_test_frame`,
`sws_is_noop`, `ff_sws_color_map_noop`, `ff_range_add`, the pass machinery and
the `run_copy`/`run_rgb0`/`run_xyz2rgb`/`run_rgb2xyz` kernels) are covered by
unit tests in the respective modules.

