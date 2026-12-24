#!/usr/bin/env python3
"""Generate Vivo stream fixtures + ffprobe 9.1 references.

Mirrors libavformat/vivo.c (release/9.1):
  header byte = (type<<4)|sequence, types 0..4
  type 0/2: 1-2 byte 7-bit coded length
  type 1: fixed 128 bytes, type 3: fixed 40, type 4: fixed 24
  byte 0x82 before the header byte forces a coded length read
  type-0/seq-0 payloads are "key:value\r\n" text; the probe does buf += 2
  after the coded length before comparing "Version:Vivo/", so the text starts
  with a blank line.
"""
import os
import struct
import subprocess

OUT = os.path.dirname(os.path.abspath(__file__))


def enc_len(n):
    if n < 128:
        return bytes([n & 0x7F])
    assert n < 16384
    return bytes([0x80 | ((n >> 7) & 0x7F), n & 0x7F])


def pkt(ptype, seq, payload=b"", two_byte_len=False, prefix_82=False):
    h = (ptype << 4) | seq
    fixed = {1: 128, 3: 40, 4: 24}
    if ptype in fixed and not two_byte_len and not prefix_82:
        assert len(payload) == fixed[ptype]
        return bytes([h]) + payload
    if ptype in fixed:
        return bytes(([0x82] if prefix_82 else []) + [h]) + enc_len(len(payload)) + payload
    return bytes(([0x82] if prefix_82 else []) + [h]) + enc_len(len(payload)) + payload


def header(lines, two_byte_len=False):
    # Leading blank line: the probe skips 2 bytes after the coded length.
    # Trailing blank line keeps even one-line headers >= 21 bytes (probe min).
    text = b"\r\n" + b"".join(l + b"\r\n" for l in lines) + b"\r\n"
    return pkt(0, 0, text, two_byte_len=two_byte_len)


def vid(n=128, byte=0x11):
    return bytes([byte]) * n


def aud(n=40, byte=0x33):
    return bytes([byte]) * n


cases = {}
# Valid v1: one-byte length header, H.263 + G.723.1. Video type1 seq1 merges
# with type2 seq1 (variable length 3); audio type3 seq2 merges with type4 seq2.
cases["vivo_v1.viv"] = (
    header([
        b"Version:Vivo/1.",
        b"Width:320",
        b"Height:240",
        b"FPS:15.0",
        b"SamplingFrequency:8000",
        b"Duration:1500",
        b"Artist:Test",
    ])
    + pkt(1, 1, vid(128, 0x11))
    + pkt(2, 1, b"\x22\x23\x24")
    + pkt(3, 2, aud(40, 0x33))
    + pkt(4, 2, aud(24, 0x44))
)
# Valid v2: Siren, duration 320 for audio packets, two-byte length header.
cases["vivo_v2.viv"] = (
    header([
        b"Version:Vivo/2.0",
        b"Width:160",
        b"Height:120",
        b"FPS:25",
        b"SamplingFrequency:16000",
        b"Duration:2000",
        b"Album:Second",
    ], two_byte_len=True)
    + pkt(1, 0, vid(128, 0x55))
    + pkt(3, 0, aud(40, 0x66))
    + pkt(4, 0, aud(24, 0x77))
)
# Valid: TimeUnitNumerator/Denominator takes precedence over FPS.
cases["vivo_timeunit.viv"] = (
    header([
        b"Version:Vivo/1.0",
        b"Width:176",
        b"Height:144",
        b"TimeUnitNumerator:25000",
        b"TimeUnitDenominator:1000",
        b"FPS:99.0",
        b"SamplingFrequency:11025",
    ])
    + pkt(1, 1, vid(128, 0x21))
)
# Valid: no FPS/TimeUnit -> fallback 1/25, default 8000 Hz.
cases["vivo_fps_fallback.viv"] = (
    header([
        b"Version:Vivo/1.0",
        b"Width:320",
        b"Height:200",
    ])
    + pkt(1, 1, vid(128, 0x31))
)
# Valid: fractional FPS goes through av_d2q(d, 10000) then av_inv_q.
cases["vivo_fps_double.viv"] = (
    header([
        b"Version:Vivo/2.0",
        b"Width:320",
        b"Height:240",
        b"FPS:29.97",
        b"SamplingFrequency:22050",
    ])
    + pkt(1, 1, vid(128, 0x41))
)
# Valid: 0x82 prefix on a fixed-size type forces an encoded length (5), which
# overrides the type-1 constant 128.
cases["vivo_prefix82.viv"] = (
    header([
        b"Version:Vivo/1.0",
        b"Width:64",
        b"Height:64",
        b"FPS:10",
    ])
    + bytes([0x82, 0x11]) + enc_len(5) + b"\x99" * 5
)
# Valid: duplicate metadata key -> av_dict_set overwrites; unknown integer key
# stays metadata; malformed integer key stays metadata.
cases["vivo_metadata.viv"] = (
    header([
        b"Version:Vivo/1.0",
        b"Width:320",
        b"Height:240",
        b"FPS:12",
        b"Artist:First",
        b"Artist:Second",
        b"UnknownInt:123",
        b"BadWidth:320x",
        b"Empty:",
    ])
    + pkt(1, 1, vid(128, 0x51))
)
# Valid: truncated video payload -> short packet with AV_PKT_FLAG_CORRUPT.
cases["vivo_trunc_payload.viv"] = (
    header([
        b"Version:Vivo/1.0",
        b"Width:320",
        b"Height:240",
        b"FPS:15",
    ])
    + bytes([0x11]) + b"\x77" * 10
)
# Valid header, no payload after the first data header packet.
cases["vivo_no_payload.viv"] = (
    header([
        b"Version:Vivo/1.0",
        b"Width:320",
        b"Height:240",
        b"FPS:15",
    ])
    + bytes([0x11])
)
# Valid probe, header errors.
cases["vivo_bad_fps.viv"] = (
    header([
        b"Version:Vivo/1.0",
        b"FPS:abc",
    ])
    + pkt(1, 1, vid(128, 0x61))
)
cases["vivo_bad_length.viv"] = (
    header([b"Version:Vivo/1.0"])
    + bytes([0x21, 0x81, 0x80]) + b"\x00" * 8
)
cases["vivo_unknown_type.viv"] = (
    header([b"Version:Vivo/1.0"])
    + bytes([0x51]) + b"\x00" * 8
)
cases["vivo_truncated_header.viv"] = (
    bytes([0x00]) + enc_len(104) + b"\r\nVersion:Vivo/1.0\r\n"
)
cases["vivo_header_only.viv"] = header([b"Version:Vivo/1.0"])
# Probe-zero / invalid header parse.
cases["vivo_bad_version.viv"] = (
    header([b"Version:Vivo/x"])
    + pkt(1, 1, vid(128, 0x71))
)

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
    print(name, "rc", r.returncode, "pkts", r.stdout.count("[PACKET]"),
          "err", r.stderr.strip().replace("\n", " | ")[:80])
