#!/usr/bin/env python3
"""Generate tri-Ace Audio Container (ACE) fixtures + ffprobe 9.1 references.

Mirrors libavformat/acedec.c (release/9.1):
  "AAC " @ 0, u32be asc_pos @ 0x40 (>= 0x44),
  "ASC " @ asc_pos, skip 0xec,
  u32be codec, u32be nb_channels (1..8), u32be size (!= 0), u32be rate (> 0),
  skip 16, then fixed block_align packets
  (block_align = (codec==4 ? 0x60 : codec==5 ? 0x98 : 0xC0) * nb_channels).
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def ace(codec=0, ch=1, rate=44100, size=384, payload=None,
        asc_pos=0x44, magic=b"AAC ", asc_magic=b"ASC ", pad_to_asc=True):
    if payload is None:
        payload = bytes((i * 7 + 3) & 0xFF for i in range(size))
    if pad_to_asc:
        b = bytearray(max(asc_pos, 0x44))
    else:
        b = bytearray(0x44)
    b[0:4] = magic
    b[0x40:0x44] = struct.pack(">I", asc_pos)
    if pad_to_asc:
        b += asc_magic
    else:
        b += b""
    b += b"\x00" * 0xec
    b += struct.pack(">IIII", codec, ch, size, rate)
    b += b"\x00" * 16
    b += payload
    return bytes(b)


cases = {}
# Valid: codec 0 -> 0xC0 block base, mono, two 192-byte packets.
cases["ace_basic.ace"] = ace(codec=0, ch=1, rate=44100, size=384)
# Valid: codec 4 (0x60) stereo -> block_align 192, joint-stereo extradata.
cases["ace_codec4_stereo.ace"] = ace(codec=4, ch=2, rate=48000, size=192)
# Valid: codec 5 (0x98) mono, 160-byte payload = 152-byte packet + 8-byte tail.
cases["ace_codec5_tail.ace"] = ace(codec=5, ch=1, rate=32000, size=160)
# Valid: non-minimal asc_pos (0x50), codec 0 stereo, duration 0 (size < block_align).
cases["ace_asc_pos_duration0.ace"] = ace(
    codec=0, ch=2, rate=22050, size=100, asc_pos=0x50,
    payload=bytes(range(100)))
# Valid header, no payload: read_packet hits EOF immediately.
cases["ace_no_payload.ace"] = ace(codec=0, ch=1, rate=8000, size=192, payload=b"")
# Invalid header field combinations (probe still 51 because the probe only
# checks the two magics and asc_pos).
cases["ace_channels0.ace"] = ace(ch=0)
cases["ace_channels9.ace"] = ace(ch=9)
cases["ace_size0.ace"] = ace(size=0, payload=b"")
cases["ace_rate0.ace"] = ace(rate=0)
cases["ace_rate_neg.ace"] = ace(rate=0xFFFFFFFF)
# Probe / header magic and position failures.
cases["ace_bad_magic.ace"] = ace(magic=b"AACX", asc_magic=b"ASCX")
cases["ace_bad_asc_magic.ace"] = ace(asc_magic=b"ASCX")
cases["ace_asc_pos_short.ace"] = ace(asc_pos=0x40)
cases["ace_asc_pos_past_eof.ace"] = ace(
    asc_pos=0x1000, payload=b"", pad_to_asc=False)
cases["ace_short.ace"] = b"AAC " + b"\x00" * 10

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
