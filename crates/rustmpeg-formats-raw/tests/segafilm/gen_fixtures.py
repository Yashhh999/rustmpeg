#!/usr/bin/env python3
"""Generate Sega FILM/CPK fixtures + ffprobe 9.1 references (segafilm.c).

FILM header (16 bytes incl. 4 pad), FDSC chunk (32 bytes for v1, 20 for the
Lemmings v0 special case), STAB chunk (base clock, sample count) and 16-byte
sample records (offset, size, timestamp + 4 pad). 0xFFFFFFFF marks audio.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def be16(v):
    return struct.pack(">H", v)


def be32(v):
    return struct.pack(">I", v)


def film(samples, version=1, fourcc=b"raw ", w=4, h=2, bpp=24, ch=2, bits=16,
         rate=44100, base_clock=1000, stab_tag=b"STAB", adx_flag=0):
    fdsc_len = 32 if version != 0 else 20
    data_offset = 16 + fdsc_len + 16 + 16 * len(samples)
    out = b"FILM" + be32(data_offset) + be32(version) + be32(0)
    fd = bytearray(fdsc_len)
    fd[0:4] = b"FDSC"
    fd[8:12] = fourcc
    fd[12:16] = be32(h)
    fd[16:20] = be32(w)
    if version != 0:
        fd[20] = bpp
        fd[21] = ch
        fd[22] = bits
        fd[23] = adx_flag
        fd[24:26] = be16(rate)
    out += bytes(fd)
    out += stab_tag + be32(0) + be32(base_clock) + be32(len(samples))
    payload = b""
    for (off, size, ts) in samples:
        out += be32(off) + be32(size) + be32(ts) + be32(0)
        payload += bytes(((off + i) & 0xFF) for i in range(size))
    assert len(out) == data_offset
    return out + payload


VSIZE = 4 * 2 * 3  # rawvideo 4x2 RGB24

cases = {}
# Saturn CPK: rawvideo + PCM_S16BE planar. The second video sample has the
# high timestamp bit set: pts masks it off, keyframe becomes 0.
cases["film_basic"] = film([
    (0, VSIZE, 1000),
    (VSIZE, 8, 0xFFFFFFFF),
    (VSIZE + 8, VSIZE, 0x800007D0),
    (2 * VSIZE + 8, 8, 0xFFFFFFFF),
    (2 * VSIZE + 16, 8, 0xFFFFFFFF),
])
# Lemmings .film: version 0 header, PCM_S8 mono 22050 Hz.
cases["film_lemmings"] = film([
    (0, 4, 500),
    (4, 8, 0xFFFFFFFF),
    (12, 4, 700),
], version=0)
# ADX audio: FDSC[23] == 2.
cases["film_adx"] = film([
    (0, 18 * 2, 0xFFFFFFFF),
    (36, VSIZE, 1000),
], adx_flag=2)
# Wrong STAB tag -> AVERROR_INVALIDDATA.
cases["film_badstab"] = film([
    (0, VSIZE, 1000),
], stab_tag=b"STAX")

for name, data in cases.items():
    ext = ".film" if "lemmings" in name else ".cpk"
    path = os.path.join(OUT, name + ext)
    with open(path, "wb") as f:
        f.write(data)
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ext],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode)
