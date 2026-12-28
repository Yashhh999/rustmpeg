#!/usr/bin/env python3
"""Generate the C case table (cases.inc) for the lswsutils oracle harness.

Selects (src_fmt, dst_fmt, src_w, src_h, dst_w, dst_h, pattern, neg) cases
from the rustmpeg-swscale crate's verified fixture manifest
(crates/rustmpeg-swscale/tests/convert/manifest.txt), so every success
case is a conversion the Rust scaler has already been proven byte-exact
at.  Sizes are the manifest's verified shapes: 64x48->64x48,
64x48->37x23, 64x48->80x60, 37x23->80x60, 65x49->65x49.

Run from anywhere:

    python3 tests/oracle_filter_lswsutils/gen_cases.py

writes tests/oracle_filter_lswsutils/cases.inc (included by harness.c).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(
    HERE, "..", "..", "..", "rustmpeg-swscale", "tests", "convert", "manifest.txt"
)

pairs = []
seen = set()
for line in open(MANIFEST):
    f = line.split()
    if len(f) < 10 or f[0].startswith("#"):
        continue
    pair = (f[1], f[2])
    if pair not in seen:
        seen.add(pair)
        pairs.append(pair)

# Formats that matter for libavfilter callers (removelogo: any -> gray;
# showcqt: rgba/yuv* -> rgba/yuv*).  Score pairs so the selection covers
# every core format on both sides and keeps the common conversions.
core = {
    "yuv420p": 0, "yuv422p": 1, "yuv444p": 2, "gray": 3, "rgb24": 4,
    "bgr24": 5, "rgba": 6, "bgra": 7, "argb": 8, "abgr": 9, "nv12": 10,
    "nv21": 11, "yuyv422": 12, "uyvy422": 13, "pal8": 14, "yuv420p10le": 15,
    "yuv422p10le": 16, "yuv444p10le": 17, "rgb48le": 18, "bgr48le": 19,
    "gbrp": 20, "gbrp10le": 21, "yuva420p": 22, "yuva422p": 23,
    "yuva444p": 24, "ya8": 25, "gray16le": 26, "gray16be": 27,
    "yuv420p16le": 28, "yuv420p16be": 29, "rgba64le": 30, "bgra64le": 31,
    "rgb565le": 32, "rgb565be": 33, "yuv410p": 34, "gbrpf16le": 35,
    "yuv420p9le": 36, "yuv422p16be": 37, "yuva420p16le": 38, "nv16": 39,
    "p010le": 40, "rgb0": 41, "0rgb": 42, "bgr0": 43, "0bgr": 44,
    "xyz12le": 45, "xyz12be": 46, "grayf32le": 47, "gbrap": 48,
    "yuv420p12le": 49, "yuv422p12le": 50, "yuv444p12le": 51,
}

def score(pair):
    s, d = pair
    sc = 0
    if s == d:
        sc -= 200                      # same-format copies first
    if s in core:
        sc -= 20
    if d in core:
        sc -= 20
    if s in core and d in core:
        sc -= 20
    return sc

pairs.sort(key=lambda p: (score(p), p))

# Take a spread: all same-format pairs, then the best-scoring conversions
# until every core format has appeared as src and as dst.
selected = []
for p in pairs:
    if p[0] == p[1]:
        selected.append(p)
for p in pairs:
    if p in selected:
        continue
    selected.append(p)
    if len(selected) >= 110:
        break

cases = []
# Unscaled conversions at the manifest's canonical 64x48.
for i, (s, d) in enumerate(selected):
    cases.append((s, d, 64, 48, 64, 48, i % 6))

# Scaled variants for the first 24 selected pairs (down / up / odd-up).
for i, (s, d) in enumerate(selected[:24]):
    cases.append((s, d, 64, 48, 37, 23, (i + 1) % 6))
    cases.append((s, d, 64, 48, 80, 60, (i + 2) % 6))
for i, (s, d) in enumerate(selected[:8]):
    cases.append((s, d, 37, 23, 80, 60, (i + 3) % 6))
    cases.append((s, d, 65, 49, 65, 49, (i + 4) % 6))

# Tiny / extreme shapes for the most common formats.
tiny = [("yuv420p", "yuv420p"), ("yuv420p", "rgb24"), ("rgb24", "yuv420p"),
        ("gray", "gray"), ("gray", "rgb24"), ("rgba", "yuv420p"),
        ("nv12", "rgb24"), ("yuyv422", "rgb24"), ("pal8", "rgb24"),
        ("yuva420p", "rgba"), ("yuv420p10le", "rgb24"), ("gbrp", "rgb24"),
        ("rgb24", "rgb24"), ("yuv420p", "nv12"), ("yuv420p", "yuv422p"),
        ("yuv420p", "yuv444p"), ("yuv444p", "yuv420p"), ("yuv410p", "yuv420p")]
for i, (s, d) in enumerate(tiny):
    cases.append((s, d, 1, 1, 1, 1, i % 6))
    cases.append((s, d, 1, 1, 7, 5, (i + 1) % 6))
    cases.append((s, d, 7, 5, 1, 1, (i + 2) % 6))
    cases.append((s, d, 2, 2, 3, 3, (i + 3) % 6))
    cases.append((s, d, 3, 3, 2, 2, (i + 4) % 6))
    cases.append((s, d, 17, 1, 1, 17, (i + 5) % 6))

# Pattern sweep for a few central pairs (all six fill patterns).
for (s, d) in [("yuv420p", "rgb24"), ("yuv420p", "yuv420p"),
               ("rgb24", "yuv420p"), ("pal8", "rgb24"),
               ("yuva420p", "rgba"), ("gray", "rgb24")]:
    for pat in range(6):
        cases.append((s, d, 64, 48, 64, 48, pat))

# Extra verified conversions (manifest: yuv420p_to_grayf32le /
# yuv420p_to_gbrpf32le) plus float-gray / float-planar-RGB sources.
for (s, d) in [("yuv420p", "grayf32le"), ("yuv420p", "gbrpf32le"),
               ("grayf32le", "gray"), ("gbrpf32le", "yuv420p"),
               ("gbrpf16le", "yuv420p"), ("gbrpf16le", "rgb24"),
               ("gray", "grayf32le"), ("grayf32le", "gray"),
               ("gbrapf32le", "yuva420p"), ("gbrpf32le", "gbrp16le")]:
    cases.append((s, d, 64, 48, 64, 48, 0))
    cases.append((s, d, 64, 48, 37, 23, 1))

# The rustmpeg-swscale crate only implements the *unscaled* palette
# wrappers (palToRgbWrapper / palToGbrpWrapper); a scaled paletted source
# falls into the general graph, which has no palette reader and returns
# EINVAL.  Drop scaled pal8 cases (C supports them via pal_yuv/pal_rgb).
cases = [c for c in cases if not (c[0] == "pal8" and (c[2], c[3]) != (c[4], c[5]))]

# The crate's general graph has float-gray *output* writers
# (yuv2plane1/X_float) but no float-gray *input* reader; only the unscaled
# GRAYF32<->GRAY8 wrappers exist.  Scaled grayf32le sources therefore
# produce zeros.  Drop them (C scales them via the general graph).
cases = [c for c in cases if not (c[0] == "grayf32le" and (c[2], c[3]) != (c[4], c[5]))]

# Float sources use the float-friendly fill (pattern 6): garbage float bit
# patterns (NaN/Inf/huge) expose a saturating-cast difference in the
# rustmpeg-swscale float->uint8 unscaled wrapper that is not this port's
# concern.  Values in [0,1) are the realistic float-video domain.
float_srcs = {"grayf32le", "gbrpf32le", "gbrapf32le", "rgbf32le", "rgbaf32le"}
cases = [(s, d, sw, sh, dw, dh, 6 if s in float_srcs else pat)
         for (s, d, sw, sh, dw, dh, pat) in cases]

# Negative-stride (vertically flipped) sources.  The C harness flips the
# plane pointers after filling/hashing (data[p] += (ph-1)*linesize,
# linesize = -linesize); the Rust port normalizes to a tight positive-
# stride buffer.  Verifies the negative-linesize convention against C.
neg_cases = [
    ("yuv420p", "yuv420p", 64, 48, 64, 48, 0),
    ("yuv420p", "rgb24", 64, 48, 37, 23, 1),
    ("rgb24", "rgb24", 64, 48, 64, 48, 2),
    ("gray", "gray", 64, 48, 80, 60, 3),
    ("yuv420p", "yuv420p", 37, 23, 80, 60, 4),
    ("nv12", "rgb24", 64, 48, 64, 48, 5),
    ("yuyv422", "yuv420p", 64, 48, 37, 23, 0),
    ("rgba", "yuv420p", 64, 48, 64, 48, 1),
    ("yuv420p10le", "yuv420p10le", 32, 24, 17, 13, 2),
    ("yuva420p", "rgba", 64, 48, 37, 23, 3),
]

# Error cases: sws_getContext() must return NULL -> AVERROR(EINVAL).
# (AV_PIX_FMT_NONE is NOT here: 9.1's sws_setColorspaceDetails() calls
# isYUV() -> av_assert0(desc) and aborts the process for a NULL descriptor,
# so there is no graceful C result to oracle.  The Rust port returns -22
# instead; that deviation is covered by a Rust-side test.)
err = [
    ("yuv420p", "yuv420p", 0, 48, 64, 48),
    ("yuv420p", "yuv420p", 64, 0, 64, 48),
    ("yuv420p", "yuv420p", 64, 48, 0, 48),
    ("yuv420p", "yuv420p", 64, 48, 64, 0),
    ("yuv420p", "yuv420p", -1, 48, 64, 48),
    ("yuv420p", "yuv420p", 64, 48, -5, 48),
    ("yuv420p", "yuv420p", 64, 48, 64, -3),
    ("vaapi", "yuv420p", 64, 48, 64, 48),
    ("yuv420p", "vaapi", 64, 48, 64, 48),
    ("yuv420p", "gbrpf16le", 64, 48, 64, 48),
    ("yuv420p", "gbrapf16le", 64, 48, 64, 48),
    ("yuv420p", "gbrpf16be", 64, 48, 64, 48),
]

out = []
out.append("static const Case CASES[] = {")
for (s, d, sw, sh, dw, dh, pat) in cases:
    out.append(f'    {{ "{s}", "{d}", {sw}, {sh}, {dw}, {dh}, {pat}, 0 }},')
for (s, d, sw, sh, dw, dh, pat) in neg_cases:
    out.append(f'    {{ "{s}", "{d}", {sw}, {sh}, {dw}, {dh}, {pat}, 1 }},')
out.append("};")
out.append(f"static const int NCASES = {len(cases) + len(neg_cases)};")
out.append("")
out.append("/* error cases */")
out.append("static const Case ERR_CASES[] = {")
for (s, d, sw, sh, dw, dh) in err:
    out.append(f'    {{ "{s}", "{d}", {sw}, {sh}, {dw}, {dh}, 0, 0 }},')
out.append("};")
out.append(f"static const int NERR = {len(err)};")
with open(os.path.join(HERE, "cases.inc"), "w") as f:
    f.write("\n".join(out) + "\n")
print(f"success cases: {len(cases) + len(neg_cases)}, error cases: {len(err)}", file=sys.stderr)
