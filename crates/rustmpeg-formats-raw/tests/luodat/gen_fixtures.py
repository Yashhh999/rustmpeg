#!/usr/bin/env python3
"""Assemble the luodat fixtures used by tests/oracle_lmlm4_luodat_mvr.rs.

luodat has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/luodatdec.c. Run this from tests/luodat/ with ffprobe 9.1
on PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

The file starts with 8 KiB of opaque data; packet headers start at 0x2000 and
follow each other directly after the previous payload:

  [0..4)     "liu " (big-endian tag)
  [4..8)     stream id (little-endian)
  [8..12)    width
  [12..16)   height
  [16..20)   fps (stream time base 1/fps)
  [20..36)   skipped
  [36..40)   key flag (1 = key)
  [40..44)   skipped
  [44..48)   index
  [48..52)   skipped
  [52..60)   pts (64-bit little-endian)
  [60..64)   packet size
  [64..128)  skipped
  [128..)    payload

The probe wants "luo " at the start, " oulliu " at 0x1ffc (which overlaps the
first header's "liu " tag), a non-zero stream id at 0x2004 and " uil" at
0x207c.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def header(stream_id=1, width=320, height=240, fps=25, key=1, index=0,
           pts=0, pkt_size=0, tag=b"liu "):
    h = bytearray(0x80)
    h[0:4] = tag
    struct.pack_into("<I", h, 4, stream_id)
    struct.pack_into("<I", h, 8, width)
    struct.pack_into("<I", h, 12, height)
    struct.pack_into("<I", h, 16, fps)
    struct.pack_into("<I", h, 0x24, key)
    struct.pack_into("<I", h, 0x2c, index)
    struct.pack_into("<Q", h, 0x34, pts)
    struct.pack_into("<I", h, 0x3c, pkt_size)
    return bytes(h)


def luodat(records):
    out = bytearray(0x2000)
    out[0:4] = b"luo "
    out[0x1ffc:0x2000] = b" oul"
    for rec in records:
        hdr = bytearray(header(**rec["hdr"]))
        hdr[0x7c:0x80] = b" uil"
        out += hdr
        out += rec["payload"]
    return bytes(out)


FIXTURES = {
    "basic": luodat([
        {"hdr": dict(stream_id=1, width=320, height=240, fps=25, key=1,
                     index=0, pts=0, pkt_size=20),
         "payload": b"\x00\x00\x00\x01\x09\xf0" + b"V" * 14},
        {"hdr": dict(stream_id=2, width=160, height=120, fps=30, key=0,
                     index=1, pts=100, pkt_size=12),
         "payload": b"\x00\x00\x00\x01\x09\xf0" + b"W" * 6},
        {"hdr": dict(stream_id=1, width=320, height=240, fps=25, key=1,
                     index=2, pts=40, pkt_size=8),
         "payload": b"\x00\x00\x00\x01\x09\xf0\x00\x00"},
    ]),
    # bad record tag: the probe still passes (it only sees the first tag),
    # then read_packet rejects it before the payload is read
    "bad_tag": luodat([
        {"hdr": dict(stream_id=1, pkt_size=4, tag=b"bad "),
         "payload": b"\x00\x00\x00\x01"},
    ]),
    "size0": luodat([
        {"hdr": dict(stream_id=1, pkt_size=0), "payload": b""},
    ]),
    # declared 40 bytes, only 8 available: short packet, CORRUPT flag
    "trunc": luodat([
        {"hdr": dict(stream_id=1, pkt_size=40),
         "payload": b"\x00\x00\x00\x01\x09\xf0\x00\x00"},
    ]),
    "same_stream": luodat([
        {"hdr": dict(stream_id=7, fps=10, pts=0, pkt_size=3),
         "payload": b"\x00\x00\x01\x09"},
        {"hdr": dict(stream_id=7, fps=10, pts=10, pkt_size=3),
         "payload": b"\x00\x00\x01\x0a"},
    ]),
    # index >= nb_streams only logs a warning; the packet still goes to the
    # stream found by id
    "index_oob": luodat([
        {"hdr": dict(stream_id=1, index=99, pkt_size=3),
         "payload": b"abc"},
    ]),
    # fps 0 -> avpriv_set_pts_info() ignores the invalid time base
    "fps0": luodat([
        {"hdr": dict(stream_id=1, fps=0, pkt_size=3), "payload": b"abc"},
    ]),
}

# The bad record tag breaks the probe's overlapping 0x1ffc magic check.
FORCED = {"bad_tag"}


def capture(path, name):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if name in FORCED:
        args += ["-f", "luodat"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.dat"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32))
        (HERE / f"{name}.dat.hex").write_text(hextext + "\n")
        ref = capture(path, name)
        (HERE / f"{name}.dat.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.dat: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
