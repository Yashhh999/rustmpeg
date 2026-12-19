#!/usr/bin/env python3
"""Assemble the MVR fixtures used by tests/oracle_lmlm4_luodat_mvr.rs.

MVR has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/mvrdec.c. Run this from tests/mvr/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Layout (little-endian):

  [0x000..0x200)  512-byte header
    [0..4)        magic (4)
    [4..8)        width
    [8..12)       height
    [0x28..0x30)  creation time in ms
    [0x30..0x34)  stream duration (stream time base 1/1000)
    [0x34..0x38)  index table size in bytes (capacity * 8)
    [0x38..0x3c)  index capacity
    [0x3c..0x40)  index count
  [0x200..)       index: per entry (start ms, chunk offset), u32 pair
  [data start..)  chunks: 16-byte local header + H.264 Annex-B NALs
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def mvr(chunks, width=640, height=360, time_meta_ms=1700000000123,
        duration=1234, entries=None, hdr_overrides=None, truncate=None,
        capacity=None):
    """entries: list of (start_ms, offset_or_None)."""
    if entries is None:
        entries = [(i * 40, None) for i in range(len(chunks))]
    if capacity is None:
        capacity = len(entries)
    index_size = 8 * capacity
    data_start = 512 + index_size
    offsets = []
    off = data_start
    for c in chunks:
        offsets.append(off)
        off += 16 + len(c)
    total = off
    h = bytearray(512)
    struct.pack_into("<I", h, 0, 4)
    struct.pack_into("<I", h, 4, width)
    struct.pack_into("<I", h, 8, height)
    struct.pack_into("<Q", h, 0x28, time_meta_ms)
    struct.pack_into("<I", h, 0x30, duration)
    struct.pack_into("<I", h, 0x34, index_size)
    struct.pack_into("<I", h, 0x38, capacity)
    struct.pack_into("<I", h, 0x3c, len(entries))
    if hdr_overrides:
        for off2, val in hdr_overrides.items():
            struct.pack_into("<I", h, off2, val)
    idx = bytearray()
    for i, (start, o) in enumerate(entries):
        off_i = offsets[i] if i < len(offsets) else data_start
        idx += struct.pack("<II", start, off_i if o is None else o)
    idx += b"\x00" * (8 * (capacity - len(entries)))
    body = bytearray()
    for i, c in enumerate(chunks):
        body += bytes([(i * 16 + j) & 0xFF for j in range(16)])
        body += c
    out = bytes(h) + bytes(idx) + bytes(body)
    if truncate is not None:
        out = out[:truncate]
    return out


FIXTURES = {
    "basic": mvr([b"\x00\x00\x00\x01\x67" + b"S" * 5,
                  b"\x00\x00\x00\x01\x68" + b"P" * 5,
                  b"\x00\x00\x00\x01\x65" + b"I" * 11]),
    # capacity 1, no entries: the header parses and the demuxer hits EOF
    "no_index": mvr([], entries=[], capacity=1),
    # index table size is not a multiple of 8
    "bad_index_size": mvr([b"abc"], hdr_overrides={0x34: 9}),
    # first chunk offset points into the header
    "offset_before_data": mvr([b"abc"], entries=[(0, 0)]),
    # zero-sized chunk
    "tiny_chunk": mvr([], entries=[(0, None)]),
    # file ends before the index table claims data starts
    "trunc_file": mvr([b"abc"], truncate=520),
    # a single-byte payload chunk
    "one_byte": mvr([b"Z"]),
}

# bad_index_size fails the probe (table size != capacity * 8).
FORCED = {"bad_index_size"}


def capture(path, name):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5", "-fflags", "noparse"]
    if name in FORCED:
        args += ["-f", "mvr"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.mvr"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32))
        (HERE / f"{name}.mvr.hex").write_text(hextext + "\n")
        ref = capture(path, name)
        (HERE / f"{name}.mvr.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.mvr: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
