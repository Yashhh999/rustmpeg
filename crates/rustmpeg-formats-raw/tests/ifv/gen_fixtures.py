#!/usr/bin/env python3
"""Assemble the IFV fixtures used by tests/oracle_raw_ifv.rs.

IFV has no muxer in FFmpeg 9.1, so every file is crafted from the header and
index logic of libavformat/ifv.c. Run this from tests/ifv/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Layout (little-endian):

  [0x000..0x011)  17-byte magic
  [0x034..0x038)  creation time (u32 seconds since the epoch)
  [0x05c..0x05e)  width u16
  [0x05e..0x060)  height u16
  [0x068..0x06c)  video codec tag ("H264")
  [0x098..0x09c)  audio sample rate u32
  [0x09c..0x0a0)  audio codec tag ("GRAW" = audio, "PCMU" = none)
  [0x0e4..0x0e8)  total video frames u32
  [0x0e8..0x0ec)  total audio frames u32
  [0x0f8..)       video index: 28-byte entries (pos, size, 8 pad, ts, 8 pad)
  [0x14918..)     audio index: 24-byte entries (pos, size, 8 pad, ts, 4 pad)
  [data..)        packet payloads referenced by (pos, size)

A continuation block (still-recording DVR) sits right after the last packet
of a block in timestamp order: 0x1c pad, vframes delta u32, aframes delta
u32, 0xc pad (audio) / 0x10 pad (video only), then the new index entries.
The demuxer emits one empty packet per continuation block (C returns 0
without touching the packet).

Video payloads are Annex-B start code + one slice NAL header + filler, so
find_stream_info's extract_extradata BSF accepts them (it errors out with
"No start code is found" otherwise). The filler is not a decodable slice;
ffprobe still succeeds (rc 0) and keeps the header-signaled 640x360.
"""
import pathlib
import os
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

MAGIC = bytes([0x11, 0xd2, 0xd3, 0xab, 0xba, 0xa9, 0xcf, 0x11,
               0x8e, 0xe6, 0x00, 0xc0, 0x0c, 0x20, 0x53, 0x65, 0x44])
SC = b"\x00\x00\x00\x01"


def find_ffprobe():
    """Walk PATH for a real ffprobe 9.1, skipping rustmpeg shadow builds
    (cargo puts target/debug on PATH, which also ships ffprobe.exe)."""
    for d in os.environ.get("PATH", "").split(os.pathsep):
        cand = os.path.join(d, "ffprobe.exe")
        if not os.path.isfile(cand):
            continue
        try:
            v = subprocess.run([cand, "-version"], capture_output=True, timeout=30)
        except Exception:
            continue
        text = (v.stdout + v.stderr).decode("utf-8", "replace")
        if "rustmpeg" in text:
            continue
        if "9.1" in text:
            return cand
    raise SystemExit("no real ffprobe 9.1 on PATH")


def header(width=640, height=360, sample_rate=48000, aud_tag=b"PCMU",
           creation=1700000000, total_v=0, total_a=0, vid_tag=b"H264"):
    h = bytearray(0xec)
    h[0:17] = MAGIC
    struct.pack_into("<I", h, 0x34, creation)
    struct.pack_into("<H", h, 0x5c, width)
    struct.pack_into("<H", h, 0x5e, height)
    h[0x68:0x6c] = vid_tag
    struct.pack_into("<I", h, 0x98, sample_rate)
    h[0x9c:0xa0] = aud_tag
    struct.pack_into("<I", h, 0xe4, total_v)
    struct.pack_into("<I", h, 0xe8, total_a)
    return h


def video_index(entries):
    """entries: list of (pos, size, ts); 28 bytes each."""
    out = bytearray()
    for pos, size, ts in entries:
        out += struct.pack("<II", pos, size)
        out += b"\x00" * 8
        out += struct.pack("<I", ts)
        out += b"\x00" * 8
    return out


def audio_index(entries):
    """entries: list of (pos, size, ts); 24 bytes each."""
    out = bytearray()
    for pos, size, ts in entries:
        out += struct.pack("<II", pos, size)
        out += b"\x00" * 8
        out += struct.pack("<I", ts)
        out += b"\x00" * 4
    return out


def vp(seed, n=12, idr=False):
    """Video packet: Annex-B start code + slice NAL + filler."""
    return SC + (b"\x65" if idr else b"\x41") + bytes((seed * 31 + j) & 0xFF
                                                       for j in range(n))


def ap(seed, n=8):
    """Audio packet: raw PCM filler."""
    return bytes((seed * 17 + j) & 0xFF for j in range(n))


def video_basic():
    """3 video frames, no audio."""
    ps = [vp(1, 12, True), vp(2, 12), vp(3, 12)]
    out = bytearray(0x200)
    out[0:0xec] = header(total_v=3)
    pos = 0x200
    entries = []
    for i, p in enumerate(ps):
        entries.append((pos, len(p), i * 40))
        pos += len(p)
    out[0xf8:0xf8 + 28 * len(entries)] = video_index(entries)
    out += b"".join(ps)
    return bytes(out)


def audio_basic():
    """2 video + 2 audio frames interleaved by timestamp (0/40/80/120)."""
    v0, a0, v1, a1 = vp(1), ap(2), vp(3), ap(4)
    data = 0x14a00
    out = bytearray(data)
    out[0:0xec] = header(total_v=2, total_a=2, aud_tag=b"GRAW")
    out[0xf8:0xf8 + 56] = video_index(
        [(data, len(v0), 0), (data + len(v0) + len(a0), len(v1), 80)])
    out[0x14918:0x14918 + 48] = audio_index(
        [(data + len(v0), len(a0), 40),
         (data + len(v0) + len(a0) + len(v1), len(a1), 120)])
    out += v0 + a0 + v1 + a1
    return bytes(out)


def video_chunked():
    """2 chunks of 2 video frames: exercises the continuation path."""
    v0, v1, v2, v3 = vp(1, 12, True), vp(2, 12), vp(3, 12), vp(4, 12)
    out = bytearray(0x200)
    out[0:0xec] = header(total_v=2)
    out[0xf8:0xf8 + 56] = video_index(
        [(0x200, len(v0), 0), (0x200 + len(v0), len(v1), 40)])
    out += v0 + v1
    out += bytearray(0x1c) + struct.pack("<I", 2) + bytearray(0x10)
    data = len(out) + 56                       # after the new entries
    out += video_index([(data, len(v2), 80), (data + len(v2), len(v3), 120)])
    out += v2 + v3
    return bytes(out)


def audio_chunked():
    """2 chunks of 2 video + 2 audio frames: audio+video continuation."""
    v0, a0, v1, a1 = vp(1), ap(2), vp(3), ap(4)
    v2, a2, v3, a3 = vp(5), ap(6), vp(7), ap(8)
    data = 0x14a00
    out = bytearray(data)
    out[0:0xec] = header(total_v=2, total_a=2, aud_tag=b"GRAW")
    out[0xf8:0xf8 + 56] = video_index(
        [(data, len(v0), 0), (data + len(v0) + len(a0), len(v1), 80)])
    out[0x14918:0x14918 + 48] = audio_index(
        [(data + len(v0), len(a0), 40),
         (data + len(v0) + len(a0) + len(v1), len(a1), 120)])
    out += v0 + a0 + v1 + a1                   # chunk 0, ts order
    out += (bytearray(0x1c) + struct.pack("<I", 2) + struct.pack("<I", 2)
            + bytearray(0xc))                  # continuation
    v2_pos = len(out) + 56 + 48                # after the new entries
    out += video_index(
        [(v2_pos, len(v2), 160), (v2_pos + len(v2) + len(a2), len(v3), 240)])
    out += audio_index(
        [(v2_pos + len(v2), len(a2), 200),
         (v2_pos + len(v2) + len(a2) + len(v3), len(a3), 280)])
    out += v2 + a2 + v3 + a3
    return bytes(out)


def trunc_index():
    """Claim 5 video entries but carry only 2 full + a partial one: the
    header parse runs into EOF on the 4th entry."""
    data = bytearray(video_basic())
    struct.pack_into("<I", data, 0xe4, 5)
    return bytes(data[:0xf8 + 2 * 28 + 10])


def bad_vid_magic():
    """Unknown video codec tag: avpriv_request_sample is log-only."""
    p = vp(1, 12, True)
    out = bytearray(0x200)
    out[0:0xec] = header(total_v=1, vid_tag=b"XXXX")
    out[0xf8:0xf8 + 28] = video_index([(0x200, len(p), 0)])
    out += p
    return bytes(out)


def bad_aud_magic():
    """Unknown audio codec tag: log-only, no audio stream."""
    p = vp(1, 12, True)
    out = bytearray(0x200)
    out[0:0xec] = header(total_v=1, aud_tag=b"XXXX")
    out[0xf8:0xf8 + 28] = video_index([(0x200, len(p), 0)])
    out += p
    return bytes(out)


def zero_frames():
    """Header only, zero frames: the continuation path must hit EOF."""
    return bytes(header(total_v=0, total_a=0))


def short_header():
    """File ends inside the header: parses with zero-filled fields."""
    h = bytearray(header(total_v=0, total_a=0))
    # The 0x24 skip fails at EOF, so width/height are read at 0x38/0x3a.
    struct.pack_into("<H", h, 0x38, 320)
    struct.pack_into("<H", h, 0x3a, 240)
    return bytes(h[:0x50])


FIXTURES = {
    "video_basic": video_basic,
    "audio_basic": audio_basic,
    "video_chunked": video_chunked,
    "audio_chunked": audio_chunked,
    "trunc_index": trunc_index,
    "bad_vid_magic": bad_vid_magic,
    "bad_aud_magic": bad_aud_magic,
    "zero_frames": zero_frames,
    "short_header": short_header,
}


def capture(path, ffprobe):
    args = [ffprobe, "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5", "-fflags", "noparse",
            path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    ffprobe = find_ffprobe()
    print(f"ffprobe: {ffprobe}")
    for name, build in FIXTURES.items():
        data = build()
        path = HERE / f"{name}.ifv"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32))
        (HERE / f"{name}.ifv.hex").write_text(hextext + "\n")
        ref = capture(path, ffprobe)
        (HERE / f"{name}.ifv.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.ifv: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
