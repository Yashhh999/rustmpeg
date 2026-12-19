#!/usr/bin/env python3
"""Craft the ACT Voice fixtures used by tests/oracle_act.rs.

ACT has no muxer in FFmpeg 9.1, so files follow libavformat/act.c:

  0    "RIFF" u32 size "WAVE" "fmt " u32 16
  20   WAVEFORMATEX
  256  u8 0x84, u16le msec, u8 sec, u32le min  (probe marker + duration)
  512  G.729 frames, 512-byte interleaving chunks

Run this from tests/act/ with ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def audio(n, seed=0):
    return bytes(((seed + i) * 73 + 19) & 0xFF for i in range(n))


def act(chunks=2, tag=0x2222, rate=8000, sec=1, msec=0, minute=0,
        fmt_size=16, bits=8, block_align=10, extra_fmt=b"", seed=0):
    data = bytearray(audio(chunks * 512, seed))
    hdr = bytearray(512)
    hdr[0:4] = b"RIFF"
    struct.pack_into("<I", hdr, 4, 36 + len(data))
    hdr[8:12] = b"WAVE"
    hdr[12:16] = b"fmt "
    struct.pack_into("<I", hdr, 16, fmt_size)
    struct.pack_into("<HHIIHH", hdr, 20, tag, 1, rate, rate * block_align,
                     block_align, bits)
    hdr[36:40] = b"data"
    struct.pack_into("<I", hdr, 40, len(data))
    hdr[256] = 0x84
    struct.pack_into("<H", hdr, 257, msec)
    hdr[259] = sec
    struct.pack_into("<I", hdr, 260, minute)
    if extra_fmt:
        hdr[20 + 16:20 + 16 + len(extra_fmt)] = extra_fmt
    return bytes(hdr) + bytes(data)


# WAVEFORMATEXTENSIBLE: cbSize 22, valid bits 8, mask 0 (mono), GUID PCM.
EXT = struct.pack("<HHI", 22, 8, 0) + struct.pack("<I", 1) + \
    b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"

FIXTURES = {
    # two 512-byte chunks, one second
    "act_8k": act(),
    # three chunks and a duration needing rounding: 1 min 2 s 345 ms
    "act_round": act(chunks=3, minute=1, sec=2, msec=345),
    # one chunk
    "act_one": act(chunks=1, sec=0, msec=10),
    # WAVEFORMATEXTENSIBLE fmt chunk (40 bytes)
    "act_ext": act(tag=0xFFFE, fmt_size=40, extra_fmt=EXT),
    # plain fmt chunk with a cbSize tail: the tail becomes extradata
    "act_cb": act(fmt_size=40, extra_fmt=struct.pack("<H", 22) + bytes(range(22))),
    # 44100 Hz is rejected by read_header
    "act_bad_rate": act(rate=44100),
    # truncated audio: 188 data bytes -> 18 packets then a short read
    "act_short": act()[:700],
    # corrupt RIFF magic: probe 0; header still seeks and parses
    "act_bad_probe": b"RIFX" + act()[4:],
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-f", "act", "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + ".act.hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                           newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.act"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path)
        (HERE / f"{name}.act.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.act: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
