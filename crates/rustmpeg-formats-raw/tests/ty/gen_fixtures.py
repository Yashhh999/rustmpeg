#!/usr/bin/env python3
"""Generate TiVo TY fixtures + ffprobe 9.1 references (libavformat/ty.c).

A TY file is a 128 KiB "master" chunk (probe signature) followed by 128 KiB
data chunks: a 4-byte header (record count), `num_recs` 16-byte record
headers, then the record payloads. Record header: rec_size (20 bits),
subrec_type (low nibble of byte 2), rec_type (byte 3), ty_pts (BE u64 at
byte 8).

References are captured with:

    ffprobe -v error -fflags +noparse -show_format -show_streams \
            -show_packets -show_data_hash md5 <file>

`-fflags +noparse` disables the AVSTREAM_PARSE_FULL_RAW parsers that
ty.c requests, so the reference packets are exactly the demuxer's.
"""
import os
import struct
import subprocess
import sys

OUT = os.path.dirname(os.path.abspath(__file__))
CHUNK_SIZE = 128 * 1024
TIVO_PES_FILEID = 0xF5467ABD

FFPROBE = os.environ.get("TY_FFPROBE", "ffprobe")


def master_chunk():
    c = bytearray(CHUNK_SIZE)
    struct.pack_into(">I", c, 0, TIVO_PES_FILEID)
    struct.pack_into(">I", c, 4, 2)
    struct.pack_into(">I", c, 8, CHUNK_SIZE)
    return bytes(c)


def record(rec_size, subrec, rec_type, ty_pts, payload):
    h = bytearray(16)
    h[0] = (rec_size >> 12) & 0x7F
    h[1] = (rec_size >> 4) & 0xFF
    h[2] = ((rec_size & 0x0F) << 4) | (subrec & 0x0F)
    h[3] = rec_type
    struct.pack_into(">Q", h, 8, ty_pts)
    return bytes(h) + payload


def data_chunk(records, num_recs=None):
    if num_recs is None:
        num_recs = len(records)
    c = bytearray(CHUNK_SIZE)
    c[0] = num_recs & 0xFF
    hdrs = b"".join(r[:16] for r in records)
    c[4:4 + len(hdrs)] = hdrs
    pos = 4 + len(hdrs)
    for r in records:
        p = r[16:]
        c[pos:pos + len(p)] = p
        pos += len(p)
    return bytes(c)


def encode_pts(pts):
    p = pts & 0x1FFFFFFFF
    return bytes([
        0x21 | ((p >> 29) & 0x0E),
        (p >> 22) & 0xFF,
        (((p >> 15) & 0x7F) << 1) | 1,
        (p >> 7) & 0xFF,
        ((p & 0x7F) << 1) | 1,
    ])


def pes(pts, payload, stream_id, extra_header=0):
    """Standard PES: 00 00 01 sid | len | 0x80 0x80 | hdrlen | PTS(5) |
    extra_header zeros | payload."""
    body = encode_pts(pts) + b"\x00" * extra_header + payload
    hdr = (bytes([0, 0, 1, stream_id]) + struct.pack(">H", len(body))
           + b"\x80\x80" + bytes([5 + extra_header]))
    return hdr + body


def dtivo_pes(pts, payload, stream_id):
    """DTiVo MPEG PES: 00 00 01 sid | len | PTS(5) | payload (11 bytes)."""
    body = encode_pts(pts) + payload
    return (bytes([0, 0, 1, stream_id]) + struct.pack(">H", len(body)) + body)


cases = {}

# ---------------------------------------------------------------------------
# Series 1, Stand-Alone, MPEG audio.
# ---------------------------------------------------------------------------
video_pes = pes(90000, bytes([0xAA] * 44), 0xE0, extra_header=2)
audio_pes = pes(180000, bytes([0xBB] * 26), 0xC0)
pes_only = pes(270000, b"", 0xC0, extra_header=2)
cases["ty_s1_sa_mpeg"] = master_chunk() + data_chunk([
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(len(video_pes), 0x0, 0xE0, 0, video_pes),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(16, 0x3, 0xC0, 0, pes_only),
    record(20, 0x4, 0xC0, 0, b"\xCC" * 20),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
])

# ---------------------------------------------------------------------------
# Series 2, DTiVo, AC-3 audio.
# ---------------------------------------------------------------------------
v1 = pes(90000, bytes([0xAA] * 44), 0xE0, extra_header=2)
v2 = pes(120000, bytes([0xDD] * 44), 0xE0, extra_header=2)
a1 = pes(180000, bytes([0xBB] * 26), 0xBD)
a2 = pes(210000, bytes([0xEE] * 26), 0xBD)
cases["ty_s2_dtivo_ac3"] = master_chunk() + data_chunk([
    record(len(v1), 0xB, 0xE0, 0, v1),
    record(len(a1), 0x9, 0xC0, 0, a1),
    record(len(v2), 0xB, 0xE0, 0, v2),
    record(len(a2), 0x9, 0xC0, 0, a2),
    record(len(v1), 0xB, 0xE0, 0, v1),
    record(len(a1), 0x9, 0xC0, 0, a1),
])

# ---------------------------------------------------------------------------
# Series 2, Stand-Alone, MPEG audio (pes_length 16).
# ---------------------------------------------------------------------------
v1 = pes(90000, bytes([0xAA] * 44), 0xE0, extra_header=2)
v2 = pes(120000, bytes([0xDD] * 44), 0xE0, extra_header=2)
a1 = pes(180000, bytes([0xBB] * 26), 0xC0, extra_header=2)
a2 = pes(210000, bytes([0xEE] * 26), 0xC0, extra_header=2)
cases["ty_s2_sa_mpeg"] = master_chunk() + data_chunk([
    record(len(v1), 0xB, 0xE0, 0, v1),
    record(len(a1), 0x3, 0xC0, 0, a1),
    record(len(v2), 0xB, 0xE0, 0, v2),
    record(len(a2), 0x3, 0xC0, 0, a2),
    record(16, 0x0, 0x05, 0, b"\x00" * 16),
])

# ---------------------------------------------------------------------------
# Series 1, DTiVo, MPEG audio (pts_offset 6, pes_length 11).
# ---------------------------------------------------------------------------
video_pes = pes(90000, bytes([0xAA] * 44), 0xE0, extra_header=2)
audio_pes = dtivo_pes(180000, bytes([0xBB] * 26), 0xC0)
cases["ty_s1_dtivo_mpeg"] = master_chunk() + data_chunk([
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(len(video_pes), 0x0, 0xE0, 0, video_pes),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
])

# ---------------------------------------------------------------------------
# Audio PES continuation: partial PES header at offset > 0 (packet trimmed
# to the prefix), then a subrec 2 record completing the header, then a
# bare subrec 4 record.
# ---------------------------------------------------------------------------
audio_pes = pes(180000, bytes([0xBB] * 26), 0xC0)
part1 = bytes([0xAA, 0xBB]) + pes(180000, b"", 0xC0)[:10]
cont = bytes([0x00, 0x01]) + bytes([0xCC] * 4)
bare = bytes([0xEE] * 8)
cases["ty_audio_cont"] = master_chunk() + data_chunk([
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(12, 0x3, 0xC0, 0, part1),
    record(6, 0x2, 0xC0, 0, cont),
    record(8, 0x4, 0xC0, 0, bare),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
])

# ---------------------------------------------------------------------------
# Series 2 DTiVo AC-3 with a >1536-byte packet (2-byte padding trim).
# ---------------------------------------------------------------------------
long_ac3 = pes(180000, bytes([0xBB] * 2000), 0xBD)
short_ac3 = pes(210000, bytes([0xEE] * 26), 0xBD)
v1 = pes(90000, bytes([0xAA] * 44), 0xE0, extra_header=2)
cases["ty_s2_ac3_long"] = master_chunk() + data_chunk([
    record(len(v1), 0xB, 0xE0, 0, v1),
    record(len(long_ac3), 0x9, 0xC0, 0, long_ac3),
    record(len(short_ac3), 0x9, 0xC0, 0, short_ac3),
    record(len(v1), 0xB, 0xE0, 0, v1),
    record(len(long_ac3), 0x9, 0xC0, 0, long_ac3),
    record(16, 0x0, 0x05, 0, b"\x00" * 16),
])

# ---------------------------------------------------------------------------
# Error / edge cases.
# ---------------------------------------------------------------------------
# Data chunk with < 5 records: read_header cannot classify.
cases["ty_badhdr"] = master_chunk() + data_chunk(
    [record(16, 0x6, 0xE0, 0, b"\x01" * 16)] * 3)

# Valid data chunk followed by 10 zero bytes: EOF after the data chunk.
cases["ty_trunc"] = master_chunk() + data_chunk([
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(len(video_pes), 0x0, 0xE0, 0, video_pes),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
]) + b"\x00" * 10

# No master chunk: probe score 0, only reachable with -f ty.
cases["ty_nomaster"] = data_chunk([
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(len(video_pes), 0x0, 0xE0, 0, video_pes),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
])

# Master chunk + records with no recognizable video/audio subrec types.
cases["ty_unrecognized"] = master_chunk() + data_chunk([
    record(16, 0x0, 0x05, 0, b"\x00" * 16),
    record(16, 0x1, 0x05, 0, b"\x00" * 16),
    record(16, 0x2, 0x05, 0, b"\x00" * 16),
    record(16, 0x3, 0x05, 0, b"\x00" * 16),
    record(16, 0x4, 0x05, 0, b"\x00" * 16),
])

# Master chunk + a data chunk whose first 4 bytes are zero (get_chunk EOF).
cases["ty_zerohdr"] = master_chunk() + data_chunk([], num_recs=0)

# ---------------------------------------------------------------------------
# 16-bit record count (chunk[3] & 0x80): num_recs = (chunk[1] << 8) + chunk[0].
# ---------------------------------------------------------------------------
_chunk16 = bytearray(data_chunk([
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(len(video_pes), 0x0, 0xE0, 0, video_pes),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
]))
_chunk16[3] = 0x80  # 16-bit rec count marker
_chunk16[1] = 0x00  # num_recs high byte (5)
cases["ty_16bit"] = master_chunk() + bytes(_chunk16)

# ---------------------------------------------------------------------------
# Video subrec paths: 0x0c (pkt->data[5] |= 0x08), 0x07 (ty_pts), 0x02
# (continuation), 0x08 (no PES search), the short-PES AVERROR_INVALIDDATA
# path and the "nuke this block" short-PES path.
# ---------------------------------------------------------------------------
v_pes = pes(90000, bytes([0xAA] * 44), 0xE0, extra_header=2)
v_pes_c = pes(120000, bytes([0x11] * 44), 0xE0, extra_header=2)
v_pes_7 = pes(150000, bytes([0xCC] * 44), 0xE0, extra_header=2)
v_cont = bytes([0x55] * 30)
v_8 = bytes([0x66] * 30)
v_nuke = bytes([0, 0, 1, 0xE0, 0, 0, 0x80, 0x80, 0x05, 0, 0, 0, 0, 0])
v_err = bytes([0, 0, 1, 0xE0, 0, 0, 0x80, 0x80, 0x05, 0, 0, 0])
v_last = pes(180000, bytes([0xDD] * 44), 0xE0, extra_header=2)
ac3 = pes(300000, bytes([0xEE] * 26), 0xBD)
cases["ty_video_subrecs"] = master_chunk() + data_chunk([
    record(len(v_pes), 0xB, 0xE0, 0, v_pes),
    record(len(v_pes_c), 0xC, 0xE0, 0, v_pes_c),
    record(len(v_pes_7), 0x7, 0xE0, 0x12345678, v_pes_7),
    record(len(ac3), 0x9, 0xC0, 0, ac3),
    record(30, 0x2, 0xE0, 0, v_cont),
    record(30, 0x8, 0xE0, 0, v_8),
    record(14, 0xB, 0xE0, 0, v_nuke),
    record(12, 0xB, 0xE0, 0, v_err),
    record(len(v_last), 0xB, 0xE0, 0, v_last),
])

# ---------------------------------------------------------------------------
# Extended record headers (marker bit 0x80, rec_size 0): skipped by
# read_packet but still counted by analyze_chunk.
# ---------------------------------------------------------------------------
def ext_record(ex0, ex1, subrec, rec_type):
    h = bytearray(16)
    h[0] = 0x80 | ((ex0 >> 4) & 0x0F)
    h[1] = ((ex0 & 0x0F) << 4) | ((ex1 >> 4) & 0x0F)
    h[2] = ((ex1 & 0x0F) << 4) | (subrec & 0x0F)
    h[3] = rec_type
    return bytes(h)

cases["ty_extended"] = master_chunk() + data_chunk([
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
    ext_record(0x12, 0x34, 0x6, 0xE0),
    record(len(video_pes), 0x0, 0xE0, 0, video_pes),
    ext_record(0xAB, 0xCD, 0x3, 0xC0),
    record(len(audio_pes), 0x3, 0xC0, 0, audio_pes),
    record(16, 0x6, 0xE0, 0, b"\x01" * 16),
])

for name, data in cases.items():
    path = os.path.join(OUT, name + ".ty")
    with open(path, "wb") as f:
        f.write(data)
    forced = ["-f", "ty"] if name in ("ty_nomaster",) else []
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-fflags", "+noparse", "-show_format",
         "-show_streams", "-show_packets", "-show_data_hash", "md5"]
        + forced + [name + ".ty"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    print(name, "rc", r.returncode, "bytes", len(data))
