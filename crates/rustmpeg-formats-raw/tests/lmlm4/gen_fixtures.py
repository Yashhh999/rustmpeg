#!/usr/bin/env python3
"""Assemble the lmlm4 fixtures used by tests/oracle_lmlm4_luodat_mvr.rs.

lmlm4 has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/lmlm4.c. Run this from tests/lmlm4/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Block layout (512-byte aligned):

  [0..2)   channel number
  [2..4)   frame type: 0 = I, 1 = P, 2 = B, 3 = invalid, 4 = MPEG-1 layer 2
  [4..8)   packet size (including this header)
  [8..)    payload, then zero padding to the next 512-byte boundary
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def pad512(packet_size):
    return (-packet_size) & 511


def block(frame_type, payload, channel=0):
    size = 8 + len(payload)
    return (struct.pack(">HHI", channel, frame_type, size) + payload
            + b"\x00" * pad512(size))


def lmlm4(frames):
    out = bytearray()
    for ft, payload in frames:
        out += block(ft, payload)
    return bytes(out)


FIXTURES = {
    "basic": lmlm4([
        (0, b"\x00\x00\x01\xb6\xde\xad\xbe\xef" + b"I" * 12),
        (1, b"\x00\x00\x01\xb6" + b"P" * 4),
        (2, b"BBBBBBBB"),
        (4, b"\xff\xfc\x00\x00" + b"A" * 6),
    ]),
    "invalid_type": lmlm4([(0, b"\x00\x00\x01\xb6" * 2),
                          (3, b"x" * 8)]),
    # header-only / oversized / undersized / truncated packet blocks
    "big_size": struct.pack(">HHI", 0, 0, 1024 * 1024 + 1) + b"\x00" * 8,
    "small_size": struct.pack(">HHI", 0, 0, 8) + b"12345678",
    "trunc": struct.pack(">HHI", 0, 0, 100) + b"0123456789",
    "hdr_only": struct.pack(">HHI", 0, 0, 32),
    "audio_probe": lmlm4([(4, b"\xff\xfc\x00\x00" + b"A" * 6)]),
    "video_probe": lmlm4([(0, b"\x00\x00\x01\xb6" + b"I" * 8)]),
}

# The probe rejects these (no PES start code / no audio sync word), so
# ffprobe needs -f lmlm4 to reach the demuxer.
FORCED = {"big_size", "small_size", "trunc", "hdr_only"}


def capture(path, name):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5", "-fflags", "noparse"]
    if name in FORCED:
        args += ["-f", "lmlm4"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.lmlm4"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32))
        (HERE / f"{name}.lmlm4.hex").write_text(hextext + "\n")
        ref = capture(path, name)
        (HERE / f"{name}.lmlm4.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.lmlm4: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
