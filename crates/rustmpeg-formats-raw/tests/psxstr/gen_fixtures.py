#!/usr/bin/env python3
"""Generate PSX STR fixtures + ffprobe 9.1 references (libavformat/psxstr.c).

2352-byte CD-XA sectors: 12-byte sync header, channel at 0x11, type at 0x12,
audio fmt at 0x13, current sector (LE16) at 0x1c, sector count at 0x1e,
frame size (LE32) at 0x24, width at 0x28, height at 0x2a. Video chunk data
starts at 0x38 (0x7e0 bytes per sector); audio payload at 24 (2304 bytes).
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))

SYNC = bytes([0x00] + [0xFF] * 10 + [0x00])
CDXA_TYPE_AUDIO = 0x04
CDXA_TYPE_VIDEO = 0x02


def sector(channel=0, xtype=CDXA_TYPE_VIDEO, fmt=0, cur=0, count=1,
           frame_size=0x7E0, w=16, h=8, payload=b"", off=0x38):
    s = bytearray(2352)
    s[0:12] = SYNC
    s[0x11] = channel
    s[0x12] = xtype
    s[0x13] = fmt
    struct.pack_into("<H", s, 0x1C, cur)
    struct.pack_into("<H", s, 0x1E, count)
    struct.pack_into("<I", s, 0x24, frame_size)
    struct.pack_into("<H", s, 0x28, w)
    struct.pack_into("<H", s, 0x2A, h)
    s[off:off + len(payload)] = payload
    return bytes(s)


def video_frame(channel=0, frame_size=64, count=2, w=16, h=8, seed=0):
    out = b""
    for cur in range(count):
        payload = bytes(((seed * 37 + cur * 13 + i) & 0xFF) for i in range(0x7E0))
        out += sector(channel=channel, xtype=CDXA_TYPE_VIDEO, cur=cur, count=count,
                      frame_size=frame_size, w=w, h=h, payload=payload)
    return out


def audio_sector(channel=0, fmt=0, seed=0):
    payload = bytes(((seed * 11 + i) & 0xFF) for i in range(2304))
    return sector(channel=channel, xtype=CDXA_TYPE_AUDIO, fmt=fmt,
                  payload=payload, off=24)


cases = {}
cases["psx_basic"] = (
    video_frame(seed=1) + audio_sector(seed=2)
    + video_frame(seed=3, frame_size=100) + audio_sector(seed=4)
)
riff_hdr = b"RIFF" + struct.pack("<I", 0xDEADBEEF) + b"CDXA" + bytes(0x2C - 12)
cases["psx_riff"] = riff_hdr + video_frame(seed=5) + audio_sector(seed=6) + audio_sector(seed=9)
# A sector with frame_size > sector_count * chunk is dropped by read_packet but
# makes the probe return 0, so this file is only reachable when forced.
cases["psx_badframe"] = sector(cur=0, count=1, frame_size=0x7E0 * 2) + video_frame(seed=7)
# Valid packets followed by a truncated sector: the demuxer ends with
# AVERROR_INVALIDDATA (ffprobe ends quietly with rc 0).
cases["psx_trunc"] = (
    video_frame(seed=8) + video_frame(seed=11) + audio_sector(seed=10) + b"\x00" * 100
)

for name, data in cases.items():
    path = os.path.join(OUT, name + ".str")
    with open(path, "wb") as f:
        f.write(data)
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name + ".str"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode)
