#!/usr/bin/env python3
"""Generate raw APAC fixtures + ffprobe 9.1 references.

Mirrors libavformat/apac.c (release/9.1):
  0..16: "APAC" + 4 bytes + "PROF" + "NAD "
  u32le chunk_size, chunk_size bytes
  "PFMT" u32le pfmt_size
  u16le skip, u16le channels (1..2), u32le rate (> 0), u16le skip,
  u16le bits_per_coded_sample, padding to pfmt_size (+ odd pad)
  "PAD " + 4 bytes, then raw_packet_size (1024) packets.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def apac(ch=2, rate=44100, bits=16, payload=None, pre=b"",
         pfmt_size=12, magic_pre=b"APAC", prof=b"PROF", nad=b"NAD ",
         pfmt=b"PFMT", pad=b"PAD ", pad_body=b"\x00\x00\x00\x00",
         pre_declared=None):
    if payload is None:
        payload = bytes((i * 5 + 1) & 0xFF for i in range(1200))
    b = bytearray()
    b += magic_pre + b"\x01\x02\x03\x04" + prof + nad
    b += struct.pack("<I", len(pre) if pre_declared is None else pre_declared) + pre
    b += pfmt + struct.pack("<I", pfmt_size)
    # PFMT body: 2 + 2 + 4 + 2 + 2 = 12 bytes
    b += b"\x00\x00" + struct.pack("<H", ch) + struct.pack("<I", rate)
    b += b"\x00\x00" + struct.pack("<H", bits)
    if pfmt_size >= 12:
        b += b"\x00" * (pfmt_size - 12)
    b += b"\x00" * (pfmt_size & 1)
    b += pad + pad_body
    b += payload
    return bytes(b)


cases = {}
# Valid: stereo 44.1k, 1200 bytes -> 1024 + 176.
cases["apac_basic.apc"] = apac(ch=2, rate=44100, bits=16)
# Valid: mono 48k 8-bit, odd pfmt_size (13), pre chunk, 2048 bytes -> 2x1024.
cases["apac_mono_odd_pfmt.apc"] = apac(
    ch=1, rate=48000, bits=8, pre=b"\xde\xad\xbe\xef", pfmt_size=13,
    payload=bytes((i * 3 + 7) & 0xFF for i in range(2048)))
# Valid: short payload (100 bytes), default rates.
cases["apac_short_payload.apc"] = apac(
    ch=1, rate=8000, bits=16, payload=bytes(range(100)))
# Valid: header only, no packet data.
cases["apac_no_payload.apc"] = apac(ch=2, rate=32000, bits=16, payload=b"")
# Probe still 100 / header invalid cases.
cases["apac_channels0.apc"] = apac(ch=0)
cases["apac_channels3.apc"] = apac(ch=3)
cases["apac_rate0.apc"] = apac(rate=0)
cases["apac_rate_neg.apc"] = apac(rate=0xFFFFFFFF)
cases["apac_bad_pfmt_magic.apc"] = apac(pfmt=b"PFMX")
cases["apac_bad_pad.apc"] = apac(pad=b"PADX")
cases["apac_pre_past_eof.apc"] = apac(
    pre=b"\x00" * 4, pre_declared=0x1000, payload=b"")
# Truncate the header just after PFMT magic: read fails before PAD.
cases["apac_truncated.apc"] = apac(
    ch=2, rate=44100, bits=16, payload=b"")[:32]
# Probe-zero cases; the header also fails because PFMT is missing/wrong.
cases["apac_bad_prof.apc"] = apac(prof=b"PROX", pfmt=b"PFMX")
cases["apac_short.apc"] = b"APAC\x00\x00\x00\x00"

for name, data in cases.items():
    path = os.path.join(OUT, name)
    with open(path, "wb") as f:
        f.write(data)
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-show_packets", "-show_data_hash", "md5", name],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode, "pkts", r.stdout.count("[PACKET]"))
