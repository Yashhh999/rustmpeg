#!/usr/bin/env python3
"""Generate the deterministic probe corpus for the raw H.261 demuxer oracle.

Writes a binary length-prefixed corpus to stdout (repeated u32 LE length +
bytes).  The C harness h261_probe_oracle consumes it and emits the text
fixture (score + hex per line) that the Rust test replays.
"""
import random
import struct
import sys

cases = []

# 1) Exhaustive 1- and 2-byte inputs: covers the unsigned
#    (AV_RB16 - 1) < 0xFFU gate and the av_log2_16bit() shift range.
for b in range(256):
    cases.append(bytes([b]))
for hi in range(256):
    for lo in range(256):
        cases.append(bytes([hi, lo]))

# 2) Exhaustive 3-byte inputs over an alphabet that contains every byte
#    value the probe's shift/extract logic can see at a PSC/GOB boundary.
alpha3 = [0x00, 0x01, 0x02, 0x10, 0x11, 0x12, 0x13, 0x20, 0x7F, 0x80, 0xFE, 0xFF]
for a in alpha3:
    for b in alpha3:
        for c in alpha3:
            cases.append(bytes([a, b, c]))

# 3) Exhaustive 4-byte inputs over a smaller alphabet.
alpha4 = [0x00, 0x01, 0x10, 0x11, 0xFF]
for a in alpha4:
    for b in alpha4:
        for c in alpha4:
            for d in alpha4:
                cases.append(bytes([a, b, c, d]))

# 4) Fixed-seed pseudo-random inputs of varying length.
rng = random.Random(0x48424F21)  # "HBO!"
for _ in range(30000):
    n = rng.randint(3, 64)
    cases.append(bytes(rng.getrandbits(8) for _ in range(n)))

# 5) Structured PSC/GOB sequences.  A byte-aligned PSC is 00 01 00; a GOB
#    start code is 00 01 followed by GN in the high nibble.  QCIF GOBs are
#    1,3,5; CIF GOBs are 1..12.  The leading 0xFF is deliberate: the probe's
#    FFMAX(i-1,0) makes a PSC at byte offset 0 read one byte shifted, so a
#    leading filler byte is what lets the first PSC be observed.
def psc():
    return bytes([0x00, 0x01, 0x00, 0x00])

def gob(gn):
    return bytes([0x00, 0x01, (gn << 4) & 0xFF, 0x00])

def picture(gns, ptype=0x00):
    # ptype bit 3 is the freeze-picture-release bit the probe latches as
    # src_fmt (CIF when set, QCIF when clear).
    return bytes([0x00, 0x01, 0x00, ptype]) + b"".join(gob(g) for g in gns)

for _ in range(200):
    n = rng.randint(1, 40)
    gns = [rng.choice([0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 15]) for _ in range(n)]
    cases.append(b"\xff" + psc() + b"".join(gob(g) for g in gns))

# Valid QCIF and CIF pictures repeated, plus deliberately wrong orders.
for _ in range(50):
    n = rng.randint(1, 10)
    cases.append(b"\xff" + picture([1, 3, 5]) * n)
    cases.append(b"\xff" + picture(list(range(1, 13))) * n)
    cases.append(b"\xff" + picture([1, 2, 3, 5]) * n)
    cases.append(b"\xff" + picture([1, 3, 4, 5]) * n)
    cases.append(b"\xff" + picture([1, 3, 5]) * n + b"\x00\x01\x10\x00")
    cases.append(b"\xff" + picture([1, 3, 5]) * n + b"\x00\x01\x00\x00")
    # freeze = 1 latches the CIF LUT: CIF GOBs score, QCIF GOBs do not.
    cases.append(b"\xff" + picture(list(range(1, 13)), 0x08) * n)
    cases.append(b"\xff" + picture([1, 3, 5], 0x08) * n)

# A few valid events with a single invalid one: exercises the 25-point
# band (valid > 2*invalid + 2 but not + 6).
for _ in range(50):
    n = rng.randint(1, 4)
    cases.append(b"\xff" + picture([1, 3, 5]) * n + b"\x00\x01\x20\x00")

# 6) Edge cases around the zero-filled AVProbeData padding.
edge = [
    b"",
    b"\x00",
    b"\x00\x01",
    b"\x00\x01\x00",
    b"\x00\x01\x00\x00",
    b"\x00\x01\x00\x00\x00",
    b"\x00\x01\x00\x00\x00\x00",
    b"\x00\x01\x01",
    b"\x00\x01\x01\x00",
    b"\x00\x01\x02",
    b"\x00\x01\x10",
    b"\x00\x01\x11",
    b"\x00\x01\xff",
    b"\x00\x01\x00" + b"\x00" * 40,
    b"\x00\x01\x00\x00" + b"\x00" * 40,
    b"\x00\x01\x00\x00" + b"\xff" * 40,
    b"\xff" * 8 + b"\x00\x01\x00\x00" + b"\xff" * 8,
    b"\x00\x01\x00\x00" + b"\x00\x01\x10\x00" + b"\x00\x01\x30\x00" + b"\x00\x01\x50\x00",
    b"\x00\x01\x00\x00" + b"\x00\x01\x10\x00" + b"\x00\x01\x20\x00" + b"\x00\x01\x30\x00",
]
cases.extend(edge)

# 7) Prefixes and the full real ffmpeg-generated streams.
for name in ("qcif.h261", "cif.h261", "qcif_intra.h261"):
    with open(name, "rb") as f:
        data = f.read()
    for n in (1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
              127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024,
              1025, 2047, 2048, 4096):
        cases.append(data[:n])
    cases.append(data)

out = sys.stdout.buffer
for c in cases:
    out.write(struct.pack("<I", len(c)))
    out.write(c)
sys.stderr.write(f"corpus: {len(cases)} cases\n")
