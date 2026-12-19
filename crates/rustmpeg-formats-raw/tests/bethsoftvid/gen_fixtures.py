#!/usr/bin/env python3
"""Generate Bethesda VID fixtures + ffprobe 9.1 references (libavformat/bethsoftvid.c).

Header: 'VID\\0' + version, then LE16 nframes, width, height, global delay,
unused. Blocks: 0x02 palette (768 B), 0x7c first audio (LE16 skip + DAC byte),
0x7d audio (LE16 length), 0x03/0x01/0x04 video (LE16 duration + RLE), 0x14 EOF.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))

PALETTE_BLOCK = 0x02
FIRST_AUDIO_BLOCK = 0x7C
AUDIO_BLOCK = 0x7D
VIDEO_I_FRAME = 0x03
VIDEO_P_FRAME = 0x01
VIDEO_YOFF_P_FRAME = 0x04
EOF_BLOCK = 0x14


def le16(v):
    return struct.pack("<H", v)


def header(nframes, w, h, delay):
    return b"VID\x00" + b"\x02" + le16(nframes) + le16(w) + le16(h) + le16(delay) + le16(14)


def palette_block(pal):
    assert len(pal) == 768
    return bytes([PALETTE_BLOCK]) + pal


def audio_block(payload, dac=0, first=True):
    b = bytes([FIRST_AUDIO_BLOCK]) if first else bytes([AUDIO_BLOCK])
    if first:
        b += le16(0) + bytes([dac])
    return b + le16(len(payload)) + payload


def video_i(rle, delay=0):
    return bytes([VIDEO_I_FRAME]) + le16(delay) + rle


def video_p(rle, delay=0, yoff=None):
    if yoff is not None:
        return bytes([VIDEO_YOFF_P_FRAME]) + le16(delay) + le16(yoff) + rle
    return bytes([VIDEO_P_FRAME]) + le16(delay) + rle


W, H = 16, 8
PAL = bytes((i * 7) & 0xFF for i in range(768))
# I-frame RLE: 0xFF (127 px + color byte), 0x81 (1 px + color byte) = 128 px;
# the trailing 0x00 is the byte consumed by the npixels check.
I_RLE = bytes([0xFF, 0x11, 0x81, 0x22, 0x00])
# P-frame RLE: 0xFF (127), 0x81 (1) = 128 px.
P_RLE = bytes([0xFF, 0x81, 0x00])
AUDIO = bytes(range(16))

cases = {}
cases["bv_basic"] = (
    header(2, W, H, 3)
    + palette_block(PAL)
    + audio_block(AUDIO, dac=0)
    + video_i(I_RLE)
    + video_p(P_RLE, yoff=2)
    + bytes([EOF_BLOCK])
)
# Video before any audio: the video time base uses the default 11111 Hz.
cases["bv_video_first"] = (
    header(1, W, H, 0)
    + video_i(I_RLE)
    + audio_block(AUDIO, dac=128)
    + bytes([EOF_BLOCK])
)
# Invalid image dimensions: av_image_check_size fails in read_header.
cases["bv_bad_size"] = header(1, 0, 8, 0) + bytes([EOF_BLOCK])

for name, data in cases.items():
    path = os.path.join(OUT, name + ".vid")
    with open(path, "wb") as f:
        f.write(data)
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".vid"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode)
