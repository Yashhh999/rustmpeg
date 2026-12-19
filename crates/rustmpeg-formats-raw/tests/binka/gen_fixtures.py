#!/usr/bin/env python3
"""Craft the Bink Audio fixtures used by tests/oracle_binka.rs.

Bink Audio has no muxer in FFmpeg 9.1, so files follow the header logic of
libavformat/binka.c:

  "1FCB" version(1) channels(1) u16le rate u32le duration 8*0
         u16le entries entries*2+2 padding
  "ABEU" version(1) channels(1) 2*0 u32le rate u32le duration 8*0
         u16le entries entries*2+2 padding

followed by packets: u16 skipped, u16le size, payload. For UEBA a size of
0xFFFF is followed by the real u16le size and the u16le sample duration.

Run this from tests/binka/ with ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

TAG = "1FCB"
UEBA = "ABEU"


def payload(n, seed=0):
    return bytes(((seed + i) * 37 + 11) & 0xFF for i in range(n))


def bink(ver=1, ch=2, sr=44100, dur=88200, entries=0, pkts=None):
    if pkts is None:
        pkts = [(0x1234, payload(8)), (0x0002, payload(16, 5))]
    h = bytearray(TAG.encode())
    h.append(ver)
    h.append(ch)
    h += struct.pack("<H", sr)
    h += struct.pack("<I", dur)
    h += b"\0" * 8
    h += struct.pack("<H", entries)
    h += bytes(range(entries * 2 + 2))
    for unk, body in pkts:
        h += struct.pack("<H", unk)
        h += struct.pack("<H", len(body))
        h += body
    return bytes(h)


def ueba(ch=2, sr=48000, dur=96000, entries=0, pkts=None):
    if pkts is None:
        pkts = [(0x1234, payload(8))]
    h = bytearray(UEBA.encode())
    h.append(1)
    h.append(ch)
    h += b"\0\0"
    h += struct.pack("<I", sr)
    h += struct.pack("<I", dur)
    h += b"\0" * 8
    h += struct.pack("<H", entries)
    h += bytes(range(entries * 2 + 2))
    for item in pkts:
        if item[0] == "special":
            _, real, duration, body = item
            h += struct.pack("<H", 0)
            h += struct.pack("<HHH", 0xFFFF, real, duration)
            h += body
        else:
            unk, body = item
            h += struct.pack("<H", unk)
            h += struct.pack("<H", len(body))
            h += body
    return bytes(h)


FIXTURES = {
    # plain Bink Audio, two packets
    "bik_basic": bink(),
    # version 2 still probes as Bink
    "bik_v2": bink(ver=2, ch=1, sr=22050, dur=11025),
    # entries table is skipped
    "bik_entries": bink(entries=3, pkts=[(0, payload(4))]),
    # sample rate 8000: DCT duration 480
    "bik_8k": bink(ch=1, sr=8000, dur=8000, pkts=[(0, payload(8))]),
    # version byte 3: probe 0 but the demuxer still reads it
    "bik_bad_probe": bink(ver=3, pkts=[(0, payload(8))]),
    # UEBA variant: extradata "2"
    "bik_ueba": ueba(),
    # UEBA special packet: real size + duration 1000 (padding 920 at 48 kHz)
    "bik_ueba_special": ueba(pkts=[
        (0, payload(8)),
        ("special", 12, 1000, payload(12, 7)),
    ]),
    # UEBA special packet with duration 0: no discard padding
    "bik_ueba_zero": ueba(pkts=[("special", 6, 0, payload(6, 3))]),
    # zero sample rate in a UEBA header is rejected
    "bik_ueba_bad_rate": ueba(sr=0),
    # declared packet size larger than the payload
    "bik_truncated": bink(pkts=[(0, payload(4))]) + struct.pack("<HH", 0, 100) + b"abcde",
}


def capture(path):
    args = ["ffprobe", "-hide_banner", "-f", "binka", "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + ".binka.hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                             newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.binka"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path)
        (HERE / f"{name}.binka.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.binka: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
