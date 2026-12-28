#!/usr/bin/env python3
"""Generate the probe corpus for img2dec_probe_oracle.c.

Writes a binary corpus of (filename, buffer) records to stdout:

    [u32 LE fn_len][fn bytes][u32 LE data_len][data bytes] ...

Sections:
  * exhaustive 1-byte inputs,
  * exhaustive 2-byte inputs over a 50-byte interesting alphabet,
  * exhaustive 3-byte inputs over a 12-byte alphabet,
  * targeted per-format structured cases (magic bytes, header field
    boundary values, marker state-machine paths, chunk walks),
  * fixed-seed random inputs (lengths 0..80) over a filename pool,
  * every prefix of a set of ffmpeg-generated real images.

Usage:  python3 gen_probe_corpus.py > corpus.bin
"""
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

FFMPEG = "/usr/local/bin/ffmpeg"

records = []


def add(fn: bytes, data: bytes) -> None:
    records.append((fn, data))


def emit() -> None:
    out = sys.stdout.buffer
    for fn, data in records:
        out.write(struct.pack("<I", len(fn)))
        out.write(fn)
        out.write(struct.pack("<I", len(data)))
        out.write(data)


# ---------------------------------------------------------------------------
# Exhaustive small inputs
# ---------------------------------------------------------------------------

for b in range(256):
    add(b"file.bin", bytes([b]))

ALPHABET2 = [
    0x00, 0x01, 0x08, 0x0A, 0x0D, 0x10, 0x20, 0x2C, 0x2F, 0x30, 0x31,
    0x36, 0x38, 0x39, 0x42, 0x44, 0x47, 0x49, 0x4A, 0x4D, 0x50, 0x52,
    0x53, 0x54, 0x58, 0x59, 0x5B, 0x5D, 0x62, 0x64, 0x66, 0x67, 0x69,
    0x6A, 0x6D, 0x6E, 0x70, 0x71, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x80, 0x89, 0xC0, 0xD8, 0xD9, 0xDA, 0xFF,
]
for a in ALPHABET2:
    for b in ALPHABET2:
        add(b"file.bin", bytes([a, b]))

ALPHABET3 = [0x00, 0x20, 0x2F, 0x42, 0x50, 0x52, 0x62, 0x67, 0x6A, 0x89, 0xD8, 0xFF]
for a in ALPHABET3:
    for b in ALPHABET3:
        for c in ALPHABET3:
            add(b"file.bin", bytes([a, b, c]))

# ---------------------------------------------------------------------------
# Targeted per-format cases
# ---------------------------------------------------------------------------

F_BMP = b"file.bmp"
F_CRI = b"file.cri"
F_DDS = b"file.dds"
F_DPX = b"file.dpx"
F_EXR = b"file.exr"
F_GEM = b"file.img"
F_GIF = b"file.gif"
F_HDR = b"file.hdr"
F_J2K = b"file.j2k"
F_JPEG = b"file.jpg"
F_JPEGLS = b"file.jls"
F_JPEGXL = b"file.jxl"
F_JPEGXS = b"file.jxs"
F_PAM = b"file.pam"
F_PBM = b"file.pbm"
F_PCX = b"file.pcx"
F_PFM = b"file.pfm"
F_PGM = b"file.pgm"
F_PGMYUV = b"file.pgmyuv"
F_PGX = b"file.pgx"
F_PHM = b"file.phm"
F_PCD = b"file.pcd"
F_PICTOR = b"file.pic"
F_PNG = b"file.png"
F_PPM = b"file.ppm"
F_PSD = b"file.psd"
F_QDRAW = b"file.pic"
F_QOI = b"file.qoi"
F_RW2 = b"file.rw2"
F_SGI = b"file.sgi"
F_SVG = b"file.svg"
F_SUNRAST = b"file.sun"
F_TIFF = b"file.tiff"
F_VBN = b"file.vbn"
F_WEBP = b"file.webp"
F_XBM = b"file.xbm"
F_XPM = b"file.xpm"
F_XWD = b"file.xwd"
F_RAW = b"file.raw"
F_BIN = b"file.bin"


def u32be(v):
    return struct.pack(">I", v)


def u32le(v):
    return struct.pack("<I", v)


def u16be(v):
    return struct.pack(">H", v)


def u16le(v):
    return struct.pack("<H", v)


# --- bmp_probe: 'BM' + ihsize at 14 in [12,255] + rn32 at 6 ---
for ih in (0, 11, 12, 13, 40, 124, 255, 256, 0xFFFFFFFF):
    for r in (0, 1, 0xFFFFFFFF):
        add(F_BMP, b"BM" + b"\0" * 4 + u32le(r) + b"\0" * 4 + u32le(ih))
add(F_BMP, b"BM")
add(F_BMP, b"BM" + b"\0" * 20)
add(F_BIN, b"BM" + b"\0" * 20)
add(F_BMP, b"BA" + b"\0" * 20)

# --- cri_probe: rl32==1, rl32@4==4, rn32@8=='DVCC' ---
add(F_CRI, u32le(1) + u32le(4) + b"DVCC")
add(F_CRI, u32le(1) + u32le(4) + b"DVCC" + b"\0" * 4)
add(F_CRI, u32le(0) + u32le(4) + b"DVCC")
add(F_CRI, u32le(1) + u32le(3) + b"DVCC")
add(F_CRI, u32le(1) + u32le(4) + b"dvcc")
add(F_CRI, u32le(1) + u32le(4) + b"DVCC"[:-1] + b"\0")

# --- dds_probe: rb64 magic + rl32@8/@12 nonzero ---
DDS_MAGIC = b"DDS " + u32le(124)
for a in (0, 1, 0xFFFFFFFF):
    for b in (0, 1, 0xFFFFFFFF):
        add(F_DDS, DDS_MAGIC + u32le(a) + u32le(b))
add(F_DDS, DDS_MAGIC)
add(F_DDS, b"DDS " + b"\0" * 4 + u32le(1) + u32le(1))
add(F_BIN, DDS_MAGIC + u32le(1) + u32le(1))

# --- dpx_probe: SDPX/XPDS + w/h at 0x304 ---
for magic in (b"SDPX", b"XPDS", b"SDPX"[:3] + b"X", b"\0" * 4):
    for w in (0, 1, 0xFFFFFFFF, 0x80000000):
        for h in (0, 1, 0xFFFFFFFF):
            add(F_DPX, magic + b"\0" * (0x304 - 4) + u32be(w) + u32be(h))
            add(F_DPX, magic + b"\0" * (0x304 - 4) + u32le(w) + u32le(h))
add(F_DPX, b"SDPX" + b"\0" * (0x304 + 8))
add(F_DPX, b"SDPX" + b"\0" * 10)

# --- exr_probe ---
add(F_EXR, u32le(20000630))
add(F_EXR, u32le(20000630) + b"\0" * 8)
add(F_EXR, u32le(20000631))
add(F_BIN, u32le(20000630))

# --- gem_probe ---
for w in (0, 1, 2, 3, 4):
    for h in (0, 7, 8, 779, 780):
        for planes in (0, 1, 32, 33):
            for pat in (0, 1, 8, 9):
                for rest in (0, 1):
                    hdr = u16be(w) + u16be(h) + u16be(planes) + u16be(pat)
                    hdr += u16be(rest) + u16be(rest) + u16be(rest) + u16be(rest)
                    for tag in (b"STTT", b"TIMG", b"XIMG", b"XXXX", b"\0\0\0\0"):
                        add(F_GEM, hdr + tag)
add(F_GEM, b"\0" * 20)

# --- gif_probe ---
for sig in (b"GIF87a", b"GIF89a", b"GIF88a", b"GIF8xa", b"GIF87", b"GIF89a\0"):
    for w in (0, 1, 0xFFFF):
        for h in (0, 1, 0xFFFF):
            add(F_GIF, sig + u16le(w) + u16le(h))
add(F_GIF, b"GIF89a")
add(F_BIN, b"GIF89a" + u16le(1) + u16le(1))

# --- hdr_probe ---
for s in (b"#?RADIANCE\n", b"#?RGBE\n", b"#?RADIANCE\r\n", b"#?RADIANCE", b"#?RGBE", b"#?RADIANCE\nX"):
    add(F_HDR, s)
    add(F_BIN, s)

# --- j2k_probe ---
add(F_J2K, u32be(12) + b"jP  " + u32be(0x0D0A870A))
add(F_J2K, u32be(12) + b"jP  ")
add(F_J2K, b"\xff\x4f\xff\x51")
add(F_J2K, b"\xff\x4f\xff\x51" + b"\0" * 8)
add(F_J2K, b"\xff\x4f\xff\x52")
add(F_BIN, b"\xff\x4f\xff\x51")

# --- jpeg_probe: marker state machine ---
def jpg(*segs):
    return b"\xff\xd8" + b"".join(segs) + b"\xff\xd9"

SOF0 = b"\xff\xc0\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0])
SOF1 = b"\xff\xc1\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0])
SOF2 = b"\xff\xc2\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0])
SOS = b"\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0])
APP0_JFIF = b"\xff\xe0\x00\x10" + b"JFIF\0" + bytes([1, 1, 0, 0, 1, 0, 1, 0, 0])
APP1_EXIF = b"\xff\xe1\x00\x10" + b"Exif\0\0" + bytes([0] * 8)
DQT = b"\xff\xdb\x00\x05" + bytes([0] * 3)
COM = b"\xff\xfe\x00\x04" + b"ab"
for sof in (SOF0, SOF1, SOF2, b"\xff\xc3\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0]),
            b"\xff\xc5\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0])):
    add(F_JPEG, jpg(sof, SOS))
    add(F_JPEG, jpg(sof, SOS, b"\xff\xd9"))  # double EOI
    add(F_JPEG, jpg(sof))  # no SOS
    add(F_JPEG, jpg(SOS))  # SOS before SOF
    add(F_JPEG, jpg(sof, APP0_JFIF, SOS))
    add(F_JPEG, jpg(sof, APP1_EXIF, SOS))
    add(F_JPEG, jpg(sof, DQT, COM, SOS))
add(F_JPEG, jpg(APP0_JFIF, SOF0, SOS))
add(F_JPEG, jpg(APP1_EXIF, SOF0, SOS))
add(F_JPEG, jpg(SOF0, SOS)[:-2])  # truncated before EOI
add(F_JPEG, b"\xff\xd8")
add(F_JPEG, b"\xff\xd8\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xf7")  # jpegls signature
add(F_JPEG, b"\xff\xd8\xff\x01")  # TEM
add(F_JPEG, b"\xff\xd8\xff\xc8")  # JPG
add(F_JPEG, b"\xff\xd8\xff\x02")  # reserved
add(F_JPEG, b"\xff\xd8\xff\xd8")  # second SOI
add(F_JPEG, b"\xff\xd8\xff\xc0\x00\x00" + SOS)  # zero-length SOF
add(F_JPEG, b"\xff\xd8\xff\xc0\xff\xff" + SOS)  # huge length
add(F_JPEG, b"\xff\xd8" + b"\xff" * 40)
add(F_JPEG, b"\xff\xd8" + b"\xff\xc0" + b"\x00\x0b" + b"\xff" * 20)
add(F_JPEG, b"\xff\xd8\xff\xe0\x00\x04JFIF")  # short APP0
add(F_JPEG, b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\0" * 20)
add(F_JPEG, b"\xff\xd8\xff\xe1\x00\x10Exif" + b"\0" * 20)
add(F_JPEG, b"\xff\xd8\xff\xdb\x00\x04" + b"\0" * 10)
add(F_JPEG, b"\xff\xd8\xff\xfe\x00\x04ab" + b"\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]))
add(F_JPEG, b"\xff\xd8\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\xd9\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xc0\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0]) + b"\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xc0\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0]) + b"\xff\xc0\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0]) + b"\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\xc0\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0]) + b"\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xe0\x00\x10JFIF\0" + b"\xff\xe0\x00\x10JFIF\0" + SOF0 + SOS)
add(F_JPEG, b"\xff\xd8" + b"\xff" * 300)
add(F_JPEG, b"\xff\xd8" + b"\x00" * 300)
add(F_JPEG, b"\xff\xd8\xff\xc0\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0]) + b"\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\x00" * 10 + b"\xff\xd9")
add(F_JPEG, b"\xff\xd8\xff\xc0\x00\x0b" + bytes([8, 0, 1, 0, 1, 1, 1, 0x11, 0]) + b"\xff\xda\x00\x08" + bytes([1, 1, 0, 0, 0x3F, 0]) + b"\xff\x00" * 10 + b"\xff\xd9")

# --- jpegls / jpegxs ---
add(F_JPEGLS, b"\xff\xd8\xff\xf7")
add(F_JPEGLS, b"\xff\xd8\xff\xf7" + b"\0" * 8)
add(F_JPEGLS, b"\xff\xd8\xff\xf6")
add(F_JPEGXS, b"\xff\x10\xff\x50")
add(F_JPEGXS, b"\xff\x10\xff\x50" + b"\0" * 8)
add(F_JPEGXS, b"\xff\x10\xff\x51")

# --- jpegxl_probe: container + codestream ---
add(F_JPEGXL, b"JXL \x0d\x0a\x87\x0a" + b"\0" * 8)
add(F_JPEGXL, b"JXL \x0d\x0a\x87\x0a")
add(F_JPEGXL, b"\xff\x0a")
add(F_JPEGXL, b"\xff\x0a" + b"\0" * 8)
add(F_JPEGXL, b"\xff\x0a" + b"\0" * 64)
add(F_JPEGXL, b"\xff\x0a" + b"\xff" * 64)
# small size header: 1 bit small=1, 5 bits height-1, 3 bits ratio, ...
for tail in range(256):
    add(F_JPEGXL, b"\xff\x0a" + bytes([tail]))
for tail in range(256):
    add(F_JPEGXL, b"\xff\x0a" + bytes([0x00, tail]))
    add(F_JPEGXL, b"\xff\x0a" + bytes([0xFF, tail]))
    add(F_JPEGXL, b"\xff\x0a" + bytes([tail, 0x00]))
    add(F_JPEGXL, b"\xff\x0a" + bytes([tail, 0xFF]))
add(F_JPEGXL, b"\xff\x0a" + bytes([0x00] * 4))
add(F_JPEGXL, b"\xff\x0a" + bytes([0xFF] * 4))
add(F_JPEGXL, b"\xff\x0a" + bytes([0x00] * 16))
add(F_JPEGXL, b"\xff\x0a" + bytes([0xFF] * 16))
add(F_JPEGXL, b"\xff\x0a" + bytes([0x00] * 64))
add(F_JPEGXL, b"\xff\x0a" + bytes([0xFF] * 64))
add(F_BIN, b"\xff\x0a" + b"\0" * 8)

# --- pam / pbm / pfm / phm / pgm / pgmyuv / ppm (pnm family) ---
for fn in (F_PAM, F_PBM, F_PFM, F_PHM, F_PGM, F_PGMYUV, F_PPM, F_BIN):
    for magic in (b"P1", b"P2", b"P3", b"P4", b"P5", b"P6", b"P7", b"PF", b"Pf", b"PH", b"Ph", b"P0", b"P8", b"P9"):
        for sep in (b"\n", b"\r\n", b"\r", b"\r\r\n", b" ", b"\t"):
            for tail in (b"", b"#", b"1", b"1 ", b"1 1", b"1 1\n255\n", b"# comment\n1 1\n255\n"):
                add(fn, magic + sep + tail)
    add(fn, b"P6\n1 1\n255\n" + b"\0" * 3)
    add(fn, b"P6")
    add(fn, b"P")
    add(fn, b"")

# --- pcx_probe: 128-byte headers ---
def pcx(ver=5, planes=1, bpp=1, xmin=0, ymin=0, xmax=1, ymax=1, pad=0, tail=b""):
    h = bytes([10, ver, planes, bpp]) + u16le(xmin) + u16le(ymin) + u16le(xmax) + u16le(ymax)
    h += b"\0" * (64 - len(h)) + bytes([pad]) + b"\0" * (128 - len(h) - 1)
    return h + tail

for ver in (0, 1, 5, 6):
    for planes in (0, 1, 2, 3, 4):
        for bpp in (0, 1, 2, 4, 8, 9):
            add(F_PCX, pcx(ver=ver, planes=planes, bpp=bpp))
for (xmin, xmax) in ((0, 0), (0, 1), (1, 0), (5, 5), (0xFFFF, 0)):
    for (ymin, ymax) in ((0, 0), (0, 1), (1, 0)):
        add(F_PCX, pcx(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax))
for pad in (0, 1, 0xFF):
    add(F_PCX, pcx(pad=pad))
add(F_PCX, pcx()[:127])
add(F_PCX, pcx()[:128])
add(F_PCX, pcx() + b"\0" * 10)
add(F_PCX, pcx(tail=b"\1" + b"\0" * 10))
add(F_PCX, pcx(tail=b"\0" * 10 + b"\1"))
add(F_BIN, pcx())

# --- pgx_probe ---
add(F_PGX, b"PG ML \0")
add(F_PGX, b"PG ML ")
add(F_PGX, b"PG ML")
add(F_PGX, b"PG ML \0" + b"\0" * 8)
add(F_BIN, b"PG ML \0")

# --- photocd_probe ---
add(F_PCD, b"PCD_OPA")
add(F_PCD, b"PCD_OPA" + b"\0" * 8)
add(F_PCD, b"PCD_IPI")
add(F_PCD, b"\0" * 0x800 + b"PCD_IPI")
add(F_PCD, b"\0" * 0x800 + b"PCD_IPI" + b"\0" * 8)
add(F_PCD, b"\0" * 0x7FF + b"PCD_IPI")
add(F_PCD, b"\0" * 0x800 + b"PCD_IP")
add(F_PCD, b"\0" * 0x807)
add(F_BIN, b"\0" * 0x800 + b"PCD_IPI")

# --- pictor_probe ---
add(F_PICTOR, u16le(0x1234))
add(F_PICTOR, u16le(0x1234) + b"\0" * 8)
add(F_PICTOR, u16le(0x3412))
add(F_BIN, u16le(0x1234))

# --- png_probe: signature + chunk walks ---
PNGSIG = b"\x89PNG\r\n\x1a\n"
def png_chunk(tag, payload):
    return u32be(len(payload)) + tag + payload + u32be(0)
add(F_PNG, PNGSIG)
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IEND", b""))
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IEND", b"") + PNGSIG)
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IEND", b"") + PNGSIG + b"X")
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IEND", b"") + PNGSIG + b"XY")
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IEND", b"") + b"\0" * 8)
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IEND", b"") + b"\0" * 7)
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IEND", b"") + b"\0" * 6)
add(F_PNG, PNGSIG + png_chunk(b"IEND", b"") + b"\0" * 8)
add(F_PNG, PNGSIG + u32be(0xFFFFFF) + b"IEND" + b"\0" * 8)
add(F_PNG, PNGSIG + u32be(0) + b"IEND" + b"\0" * 8)
add(F_PNG, PNGSIG + u32be(1) + b"IEND" + b"\0" * 8)
add(F_PNG, PNGSIG + u32be(12) + b"IEND" + b"\0" * 8)
add(F_PNG, PNGSIG + u32be(13) + b"IEND" + b"\0" * 8)
add(F_PNG, PNGSIG + b"\0" * 4 + b"IEND" + b"\0" * 8)
add(F_PNG, PNGSIG + b"\0" * 12)
add(F_PNG, PNGSIG + b"\0" * 11)
add(F_PNG, PNGSIG + b"\0" * 13)
add(F_PNG, PNGSIG + b"\0" * 100)
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IDAT", b"\0" * 10) + png_chunk(b"IEND", b""))
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IDAT", b"\0" * 10) + png_chunk(b"IEND", b"") + PNGSIG[:4])
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IDAT", b"\0" * 10) + png_chunk(b"IEND", b"") + PNGSIG[:5])
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IDAT", b"\0" * 10) + png_chunk(b"IEND", b"") + PNGSIG[:6])
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IDAT", b"\0" * 10) + png_chunk(b"IEND", b"") + PNGSIG[:7])
add(F_PNG, PNGSIG + png_chunk(b"IHDR", b"\0" * 13) + png_chunk(b"IDAT", b"\0" * 10) + png_chunk(b"IEND", b"") + PNGSIG[:8])
add(F_BIN, PNGSIG + png_chunk(b"IEND", b""))
add(F_PNG, PNGSIG[:-1])
add(F_PNG, PNGSIG + b"\xff" * 40)

# --- psd_probe ---
for ver in ((0, 1), (0, 2), (1, 1), (0, 0)):
    for reserved in (0, 1):
        for cm in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0xFFFF):
            h = b"8BPS" + bytes(ver) + b"\0" * 6
            if reserved:
                h = b"8BPS" + bytes(ver) + b"\0" * 4 + b"\0\1"
            h += u16be(cm)
            add(F_PSD, h)
            add(F_PSD, h + b"\0" * 8)
add(F_PSD, b"8BPS")
add(F_PSD, b"8BPS\0\1" + b"\0" * 20)
add(F_BIN, b"8BPS\0\1" + b"\0" * 20)

# --- qdraw_probe ---
# AV_RB64(b + 520) & 0xFFFFFFFFFFFF keeps the *low* 48 bits, i.e. bytes
# 522..528; the two nonzero AV_RB16 guards sit at 518 and 520.
QD_SIG = b"\x00\x11\x02\xff\x0c\x00"
for a in (0, 1, 0xFFFF):
    for b in (0, 1, 0xFFFF):
        data = bytearray(b"\0" * 528)
        data[518:520] = u16be(a)
        data[520:522] = u16be(b)
        data[522:528] = QD_SIG
        add(F_QDRAW, bytes(data))
# The second signature test at b + 8 is unguarded: bytes 10..16 hold the
# signature, with nonzero AV_RB16 guards at 6 and 8.
for a in (0, 1, 0xFFFF):
    for b in (0, 1, 0xFFFF):
        data = bytearray(b"\0" * 528)
        data[6:8] = u16be(a)
        data[8:10] = u16be(b)
        data[10:16] = QD_SIG
        add(F_QDRAW, bytes(data))
add(F_QDRAW, b"\0" * 527)
add(F_QDRAW, b"\0" * 528)
add(F_QDRAW, QD_SIG + b"\0" * 522)
add(F_QDRAW, QD_SIG + b"\0" * 10)
add(F_BIN, QD_SIG + b"\0" * 522)

# --- qoi_probe ---
for w in (0, 1, 0xFFFFFFFF):
    for h in (0, 1):
        for ch in (0, 1, 2, 3, 4, 5):
            for sp in (0, 1, 2):
                add(F_QOI, b"qoif" + u32be(w) + u32be(h) + bytes([ch, sp]))
add(F_QOI, b"qoif")
add(F_QOI, b"qoif" + b"\0" * 10)
add(F_BIN, b"qoif" + u32be(1) + u32be(1) + bytes([3, 0]))

# --- rw2_probe ---
add(F_RW2, b"IIU\0" + u32le(8))
add(F_RW2, b"IIU\0" + u32le(7))
add(F_RW2, b"IIU\0" + u32le(0xFFFFFFFF))
add(F_RW2, b"IIU\0")
add(F_RW2, b"IIU\0" + u32le(8) + b"\0" * 8)
add(F_BIN, b"IIU\0" + u32le(8))

# --- sgi_probe ---
for magic in (474, 475, 0):
    for b2 in (0, 1, 2, 3):
        for b3 in (0, 1, 2, 3, 4, 7):
            for v in (0, 1, 7, 8, 0xFFFF):
                add(F_SGI, u16be(magic) + bytes([b2, b3]) + u16be(v))
add(F_SGI, u16be(474) + b"\0\1\0\1")
add(F_SGI, u16be(474) + b"\0\1\0\1" + b"\0" * 8)
add(F_BIN, u16be(474) + b"\0\1\0\1")

# --- svg_probe ---
for s in (b"<svg>", b"<svg></svg>", b" <svg>", b"\n\t <svg>", b"<?xml version=\"1.0\"?><svg>",
          b"<?xml version=\"1.0\"?>\n<svg>", b"<!-- <svg> -->", b"<!--\n<svg>\n-->",
          b"<?xml?>\r\n<svg>", b"<?xml?>\r<svg>", b"<?xml?>\r\r\n<svg>",
          b"<?xml?>\n\n\n<svg>", b"<?xml?>\n<svg", b"<?xml?>\n<svgx",
          b"<?xml?>\n" + b"x" * 100 + b"<svg>", b"<?xml", b"<?xml?",
          b"<svg", b"<svgx", b"<!--", b"<", b"", b"     ", b"\0<svg>",
          b"<?xml version=\"1.0\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>",
          b"<?xml version=\"1.0\"?>\n<!-- comment -->\n<svg></svg>",
          b"<?xml version=\"1.0\"?>\n<!-- <svg> -->\n<svg></svg>",
          b"<?xml version=\"1.0\"?>\n<svg", b"<?xml version=\"1.0\"?>\n<svgx",
          b"<?xml version=\"1.0\"?>\n<", b"<?xml version=\"1.0\"?>\n",
          b"<?xml version=\"1.0\"?>\n\n", b"<?xml version=\"1.0\"?>\r",
          b"<?xml version=\"1.0\"?>\r\n", b"<?xml version=\"1.0\"?>\r\r",
          b"<?xml version=\"1.0\"?>\r\r\n", b"<?xml version=\"1.0\"?>\r\n\r\n<svg>",
          b"<?xml version=\"1.0\"?>\n\r<svg>", b"<?xml version=\"1.0\"?>\n\r\r<svg>",
          b"<?xml version=\"1.0\"?>\n\r\n<svg>",
          ):
    add(F_SVG, s)
    add(F_BIN, s)

# --- sunrast / tiff / vbn / webp / xbm / xpm / xwd ---
add(F_SUNRAST, u32be(0x59A66A95))
add(F_SUNRAST, u32be(0x59A66A95) + b"\0" * 8)
add(F_SUNRAST, u32be(0x59A66A96))
add(F_BIN, u32be(0x59A66A95))

for magic in (b"II*\0", b"MM\0*", b"II*\1", b"MM\1*", b"II", b"MM"):
    add(F_TIFF, magic)
    add(F_TIFF, magic + b"\0" * 8)
add(F_BIN, b"II*\0")

add(F_VBN, u32le(0x900DF11E) + u32le(3) + u32le(4))
add(F_VBN, u32le(0x900DF11E) + u32le(3) + u32le(4) + b"\0" * 8)
add(F_VBN, u32le(0x900DF11E) + u32le(2) + u32le(4))
add(F_VBN, u32le(0x900DF11E) + u32le(3) + u32le(3))
add(F_VBN, u32le(0x900DF11E) + u32le(3))
add(F_BIN, u32le(0x900DF11E) + u32le(3) + u32le(4))

add(F_WEBP, b"RIFF" + u32le(0) + b"WEBP")
add(F_WEBP, b"RIFF" + u32le(0) + b"WEBP" + b"\0" * 8)
add(F_WEBP, b"RIFF" + u32le(0) + b"WEPB")
add(F_WEBP, b"RIFF" + u32le(0))
add(F_BIN, b"RIFF" + u32le(0) + b"WEBP")

add(F_XBM, b"/* XBM X10 format */")
add(F_XBM, b"/* XBM X10 format */\n#define x 1")
add(F_XBM, b"#define x 1")
add(F_XBM, b"#define")
add(F_XBM, b"#defin")
add(F_XBM, b"/* XBM X10 format */"[:-1])
add(F_BIN, b"#define x 1")

add(F_XPM, b"/* XPM */")
add(F_XPM, b"/* XPM */" + b"\0" * 8)
add(F_XPM, b"/* XPM *")
add(F_XPM, b"/* XPM */\n")
add(F_BIN, b"/* XPM */")

# xwd: 100-byte header
def xwd(header_size=100, version=7, pixmap=2, depth=24, width=1, height=1,
        byteorder=0, bitmap_unit=32, bitorder=0, padding=32, bpp=24, colours=0,
        lsize=None):
    if lsize is None:
        # C unsigned 32-bit wrapping: FFALIGN(width * bpp, bpad) >> 3.
        prod = (width * bpp) & 0xFFFFFFFF
        if padding:
            aligned = ((prod + padding - 1) & 0xFFFFFFFF) & ~(padding - 1)
        else:
            aligned = 0
        lsize = aligned >> 3
    # XWDFileHeader: 25 big-endian CARD32s (100 bytes).
    h = u32be(header_size) + u32be(version) + u32be(pixmap) + u32be(depth)
    h += u32be(width) + u32be(height) + u32be(0) + u32be(byteorder)
    h += u32be(bitmap_unit) + u32be(bitorder) + u32be(padding) + u32be(bpp)
    h += u32be(lsize) + u32be(0) + u32be(0) + u32be(0) + u32be(0) + u32be(colours)
    h += b"\0" * (100 - len(h))
    return h

for depth in (0, 1, 24, 32, 33):
    for bpp in (0, 1, 24, 32, 33):
        add(F_XWD, xwd(depth=depth, bpp=bpp))
for bu in (0, 1, 8, 16, 32, 64, 56, 7):
    add(F_XWD, xwd(bitmap_unit=bu))
for pad in (0, 1, 8, 16, 32, 64, 56, 7):
    add(F_XWD, xwd(padding=pad))
for bo in (0, 1, 2):
    add(F_XWD, xwd(byteorder=bo))
    add(F_XWD, xwd(bitorder=bo))
for colours in (0, 1, 256, 257):
    add(F_XWD, xwd(colours=colours))
for w in (0, 1, 0xFFFFFFFF):
    for h in (0, 1):
        add(F_XWD, xwd(width=w, height=h))
for hs in (0, 99, 100, 101):
    add(F_XWD, xwd(header_size=hs))
for ver in (0, 6, 7, 8):
    add(F_XWD, xwd(version=ver))
for pm in (0, 1, 2, 3):
    add(F_XWD, xwd(pixmap=pm))
for ls in (0, 1, 2, 3, 4, 0xFFFFFFFF):
    add(F_XWD, xwd(lsize=ls))
add(F_XWD, xwd()[:99])
add(F_XWD, xwd()[:100])
add(F_XWD, xwd() + b"\0" * 10)
add(F_BIN, xwd())

# --- img_read_probe filenames ---
for fn in (b"file.png", b"file.PNG", b"file%03d.png", b"file%d.png", b"file%05d.jpg",
           b"file*.png", b"file?.png", b"file{1,2}.png", b"file.png", b"file.raw",
           b"file.gif", b"file.xyz", b"file", b"", b".png", b"dir.d/file.png",
           b"dir.d/file", b"file.tar.gz", b"file.pngx", b"file.png.", b"file..png",
           b"file\0.png", b"file.png\0junk", b"a.b.c.png", b"file.jpeg", b"file.pic",
           b"file.pict", b"file.pct", b"file.y", b"file.pgmyuv", b"file.pgm",
           b"file.hdr", b"file.jxl", b"file.qoi", b"file.vbn", b"file.xwd",
           b"file.svg", b"file.webp", b"file.bmp", b"file.tiff", b"file.gif"):
    for data in (b"", b"BM", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff\xd9", b"P6\n1 1\n255\n"):
        add(fn, data)

# ---------------------------------------------------------------------------
# Fixed-seed random inputs
# ---------------------------------------------------------------------------

rng = random.Random(0x1A2B3C4D)
FN_POOL = [
    b"file.png", b"file.jpg", b"file.bmp", b"file.pgm", b"file.pgmyuv",
    b"file.raw", b"file.gif", b"file%03d.png", b"file*.png", b"file",
    b"", b"file.xyz", b"file.tiff", b"file.qoi", b"file.svg", b"file.xwd",
    b"file.hdr", b"file.jxl", b"file.vbn", b"file.psd", b"file.pcx",
    b"file.ppm", b"file.pbm", b"file.pam", b"file.pfm", b"file.phm",
    b"file.pgx", b"file.dpx", b"file.exr", b"file.dds", b"file.j2k",
    b"file.jpegxs", b"file.jpegls", b"file.rw2", b"file.sgi", b"file.sun",
    b"file.xbm", b"file.xpm", b"file.cri", b"file.img", b"file.pcd",
    b"file.pic", b"file.bin",
]
for _ in range(6000):
    fn = rng.choice(FN_POOL)
    n = rng.randrange(0, 81)
    data = bytes(rng.randrange(256) for _ in range(n))
    add(fn, data)
# random inputs seeded with format magics
MAGICS = [b"BM", b"GIF89a", b"\x89PNG\r\n\x1a\n", b"\xff\xd8", b"\xff\x0a",
          b"P1", b"P2", b"P3", b"P4", b"P5", b"P6", b"P7", b"PF", b"PH",
          b"8BPS", b"qoif", b"IIU\0", b"II*\0", b"MM\0*", b"RIFF", b"#define",
          b"/* XPM */", b"#?RADIANCE\n", b"PG ML ", b"PCD_OPA", b"DDS ",
          b"SDPX", b"XPDS", b"JXL ", b"\xff\x10\xff\x50", b"\xff\xd8\xff\xf7",
          b"\xff\x4f\xff\x51", b"STTT", b"DVCC", b"\x01\xda", b"IIU"]
for _ in range(4000):
    fn = rng.choice(FN_POOL)
    magic = rng.choice(MAGICS)
    n = rng.randrange(0, 60)
    data = magic + bytes(rng.randrange(256) for _ in range(n))
    add(fn, data)

# ---------------------------------------------------------------------------
# Real images: every prefix of the first 300 bytes + the whole file
# ---------------------------------------------------------------------------

def gen_image(out: Path, w: int, h: int) -> bool:
    # The image2 muxer picks the codec from the filename extension
    # (ff_img_tags).  testsrc2 + auto pixel-format conversion.
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=1",
        "-frames:v", "1", "-f", "image2", str(out),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        return out.exists() and out.stat().st_size > 0
    except Exception:
        return False

def add_prefixes(fn: bytes, data: bytes, limit: int = 300) -> None:
    n = min(len(data), limit)
    for i in range(n + 1):
        add(fn, data[:i])
    add(fn, data)

def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        specs = [
            ("png", b"file.png", 16, 16),
            ("png", b"file.png", 1, 1),
            ("jpg", b"file.jpg", 16, 16),
            ("jpg", b"file.jpg", 8, 8),
            ("gif", b"file.gif", 16, 16),
            ("bmp", b"file.bmp", 16, 16),
            ("ppm", b"file.ppm", 16, 16),
            ("tiff", b"file.tiff", 16, 16),
            ("webp", b"file.webp", 16, 16),
            ("qoi", b"file.qoi", 16, 16),
            ("sgi", b"file.sgi", 16, 16),
            ("sun", b"file.sun", 16, 16),
            ("pcx", b"file.pcx", 16, 16),
            ("tga", b"file.tga", 16, 16),
            ("xwd", b"file.xwd", 16, 16),
            ("xbm", b"file.xbm", 16, 16),
            ("xpm", b"file.xpm", 16, 16),
            ("dpx", b"file.dpx", 16, 16),
            ("hdr", b"file.hdr", 16, 16),
            ("psd", b"file.psd", 16, 16),
            ("pbm", b"file.pbm", 16, 16),
            ("pgm", b"file.pgm", 16, 16),
            ("pam", b"file.pam", 16, 16),
            ("pfm", b"file.pfm", 16, 16),
            ("phm", b"file.phm", 16, 16),
        ]
        for ext, fn, w, h in specs:
            out = tdp / f"img.{ext}"
            if gen_image(out, w, h):
                add_prefixes(fn, out.read_bytes())
            else:
                print(f"# skip {ext}", file=sys.stderr)
    emit()


if __name__ == "__main__":
    main()
