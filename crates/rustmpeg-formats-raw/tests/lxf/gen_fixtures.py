#!/usr/bin/env python3
"""Assemble the lxf fixtures used by tests/oracle_raw_lxf.rs.

LXF has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/lxfdec.c. Run this from tests/lxf/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Packet layout (version 0, header_size 60):

  [0..8)    "LEITCH\\0\\0" ident (probed)
  [8..12)   version (LE32)
  [12..16)  header size (LE32, 60 for v0 / 72 for v1+, multiple of 4)
  [16..20)  packet type (LE32: 0 = video, 1 = audio, other = skipped)
  [20..32)  reserved (12 bytes v0 / 20 bytes v1+)
  [32..36)  video_format (LE32, video v0) / ...
  [36..40)  payload size (LE32, video v0)
  [40..44)  audio_format (LE32, audio) / vbi size (video v0)
  [44..48)  channels (LE32, audio) / vbi size (video v1+)
  [48..52)  track_size (LE32, audio)
  [52..56)  metadata size (LE32, video v0)
  [56..60)  ...

The LE32 words of the header must sum to 0 (checksum). After the header
come vbi_size bytes of VBI data, metadata_size bytes of metadata and then
the payload (video packets only).

The file header is a packet-type-0 packet whose 120-byte payload holds:
  [32..36)  duration (LE32)
  [40..44)  video_params (LE32): bits 0..3 codec tag, bits 14..21 bit rate
            (Mbps), bit 22 VBI flag
  [56..58)  record date (LE16)
  [58..60)  expiration date (LE16)
  [116..120) disk_params (LE32): bits 4..5 audio channel count exponent

Audio fields sit at 40/44/48 for every version (v0 skips 32..40 with the
p += 8, v1+ with p += 20). Video fields sit at 32/36/44/52 (v0) or
40/44/52/60 (v1+).
"""
import os
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def find_ffprobe():
    """Walk PATH, skipping rustmpeg shadow builds (target/debug)."""
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        cand = pathlib.Path(entry) / "ffprobe.exe"
        if not cand.is_file():
            continue
        try:
            v = subprocess.run([str(cand), "-version"], capture_output=True,
                               timeout=30)
        except OSError:
            continue
        if b"rustmpeg" not in v.stdout.lower() + v.stderr.lower():
            return str(cand)
    raise RuntimeError("no real ffprobe on PATH")


IDENT = b"LEITCH\x00\x00"


def le32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def checksum_fix(header):
    """Patch the first reserved LE32 (offset 20) so the header sums to 0."""
    words = [struct.unpack_from("<I", header, i)[0] for i in range(0, len(header), 4)]
    total = sum(words) & 0xFFFFFFFF
    struct.pack_into("<I", header, 20, (-total) & 0xFFFFFFFF)
    return header


def packet_header(version, ptype, fields, header_size=None):
    """Build a packet header. `fields` is a dict offset->bytes patched in."""
    if header_size is None:
        header_size = 60 if version == 0 else 72
    h = bytearray(header_size)
    h[0:8] = IDENT
    struct.pack_into("<I", h, 8, version)
    struct.pack_into("<I", h, 12, header_size)
    struct.pack_into("<I", h, 16, ptype)
    for off, data in fields.items():
        h[off:off + len(data)] = data
    return checksum_fix(h)


def video_packet(video_format, payload, version=0, vbi=b"", metadata=b""):
    """A packet-type-0 packet: header + VBI + metadata + payload."""
    hs = 60 if version == 0 else 72
    h = packet_header(
        version, 0,
        {
            32 if version == 0 else 40: le32(video_format),
            36 if version == 0 else 44: le32(len(payload)),
            44 if version == 0 else 52: le32(len(vbi)),
            52 if version == 0 else 60: le32(len(metadata)),
        },
        hs,
    )
    return bytes(h) + vbi + metadata + payload


def audio_packet(audio_format, channels, track_size, payload, version=0):
    """A packet-type-1 packet: header + payload.

    `channels` is the track mask (popcount = number of tracks). Audio
    fields are at 40/44/48 for every version.
    """
    hs = 60 if version == 0 else 72
    fields = {
        40: le32(audio_format),
        44: le32(channels),
        48: le32(track_size),
    }
    h = packet_header(version, 1, fields, hs)
    return bytes(h) + payload


def file_header(video_params, disk_params, duration=0, version=0):
    """The 120-byte file-header payload inside a type-0 packet."""
    payload = bytearray(120)
    struct.pack_into("<I", payload, 32, duration)
    struct.pack_into("<I", payload, 40, video_params)
    struct.pack_into("<I", payload, 116, disk_params)
    return video_packet(0, bytes(payload), version=version)


def lxf(video_params, disk_params, packets, version=0, duration=0):
    out = bytearray()
    out += file_header(video_params, disk_params, duration, version)
    for pkt in packets:
        out += pkt
    return bytes(out)


# video_params: tag 1 (MPEG1VIDEO), bit rate 10 Mbps -> (10 << 14)
VP_NTSC = (10 << 14) | 1
# disk_params: channel exponent 0 -> 1 << (0 + 1) = 2 channels
DP_STEREO = 0 << 4

# 16-bit PCM: audio_format low 6 bits = high 6 bits = 16 (tightly packed)
AUDIO_16 = 16 | (16 << 6)
AUDIO_24 = 24 | (24 << 6)
AUDIO_20 = 20 | (20 << 6)
AUDIO_32 = 32 | (32 << 6)

# NTSC: 8008 samples per track per audio frame -> track_size = 8008 * 2 bytes
# (16-bit), total payload = popcount(mask) * track_size.
NTSC_TRACK16 = 8008 * 2
PAL_TRACK16 = 1920 * 2

FIXTURES = {}

# --- basic: NTSC, MPEG-1 video tag 1, 16-bit stereo PCM --------------------
basic_packets = [
    # video_format bits 22..23: 0 = closed I, 1 = open I, 2 = P, 3 = B
    video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 12),
    video_packet(1 << 22, b"\x00\x00\x01\xb6" + b"P" * 8),
    audio_packet(AUDIO_16, 0b11, NTSC_TRACK16, b"A" * (2 * NTSC_TRACK16)),
    video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 6),
    audio_packet(AUDIO_16, 0b11, NTSC_TRACK16, b"B" * (2 * NTSC_TRACK16)),
    video_packet(2 << 22, b"\x00\x00\x01\xb6" + b"B" * 4),
    audio_packet(AUDIO_16, 0b11, NTSC_TRACK16, b"C" * (2 * NTSC_TRACK16)),
]
FIXTURES["basic"] = lxf(VP_NTSC, DP_STEREO, basic_packets)

# --- pal: 1920-sample audio frames -> PAL 1/25 video time base --------------
pal_packets = [
    video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 10),
    audio_packet(AUDIO_16, 0b11, PAL_TRACK16, b"A" * (2 * PAL_TRACK16)),
    video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"P" * 6),
    audio_packet(AUDIO_16, 0b11, PAL_TRACK16, b"B" * (2 * PAL_TRACK16)),
]
FIXTURES["pal"] = lxf(VP_NTSC, DP_STEREO, pal_packets)

# --- version1: version-1 headers (header_size 72) ---------------------------
v1_packets = [
    video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 10, version=1),
    audio_packet(AUDIO_16, 0b11, NTSC_TRACK16, b"A" * (2 * NTSC_TRACK16), version=1),
    video_packet(1 << 22, b"\x00\x00\x01\xb6" + b"P" * 6, version=1),
]
FIXTURES["version1"] = lxf(VP_NTSC, DP_STEREO, v1_packets, version=1)

# --- version2: version > 1 warns but parses like version 1 ------------------
v2_packets = [
    video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 10, version=2),
    audio_packet(AUDIO_16, 0b11, NTSC_TRACK16, b"A" * (2 * NTSC_TRACK16), version=2),
]
FIXTURES["version2"] = lxf(VP_NTSC, DP_STEREO, v2_packets, version=2)

# --- four-channel audio (disk_params exponent 1 -> 4 channels) -------------
FIXTURES["four_channel"] = lxf(
    VP_NTSC, 1 << 4,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
        audio_packet(AUDIO_16, 0b1111, PAL_TRACK16, b"A" * (4 * PAL_TRACK16)),
    ],
)

# --- 24-bit audio (PCM_S24LE_PLANAR) ---------------------------------------
FIXTURES["pcm24"] = lxf(
    VP_NTSC, DP_STEREO,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
        audio_packet(AUDIO_24, 0b11, 1920 * 3, b"A" * (2 * 1920 * 3)),
    ],
)

# --- 20-bit audio (PCM_LXF) ------------------------------------------------
FIXTURES["pcm20"] = lxf(
    VP_NTSC, DP_STEREO,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
        audio_packet(AUDIO_20, 0b11, 1920 * 20 // 8, b"A" * (2 * 1920 * 20 // 8)),
    ],
)

# --- 32-bit audio (PCM_S32LE_PLANAR) ---------------------------------------
FIXTURES["pcm32"] = lxf(
    VP_NTSC, DP_STEREO,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
        audio_packet(AUDIO_32, 0b11, 1920 * 4, b"A" * (2 * 1920 * 4)),
    ],
)

# --- video tags: MJPEG (0), MPEG2VIDEO (2), DVVIDEO (4), RAWVIDEO (7) ------
for tag, name in [(0, "tag_mjpeg"), (2, "tag_mpeg2"), (4, "tag_dv"),
                  (7, "tag_raw"), (9, "tag_mpeg2cbp"), (15, "tag_unknown")]:
    vp = (10 << 14) | tag
    FIXTURES[name] = lxf(
        vp, DP_STEREO,
        [video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8)],
    )

# --- vbi flag set in video_params (warning only) ---------------------------
FIXTURES["vbi_flag"] = lxf(
    VP_NTSC | (1 << 22), DP_STEREO,
    [video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8)],
)

# --- checksum error: still parses (log only) --------------------------------
bad = bytearray(lxf(VP_NTSC, DP_STEREO,
                    [video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8)]))
bad[24] ^= 0xFF  # corrupt a header word past the checksum-fix word
FIXTURES["checksum"] = bytes(bad)

# --- bad header size: read_header error ------------------------------------
h = bytearray(packet_header(0, 0, {32: le32(0), 36: le32(120)}))
struct.pack_into("<I", h, 12, 59)  # not a multiple of 4
FIXTURES["bad_headersize"] = bytes(h)

h = bytearray(packet_header(0, 0, {32: le32(0), 36: le32(120)}))
struct.pack_into("<I", h, 12, 257)  # > LXF_MAX_PACKET_HEADER_SIZE
FIXTURES["big_headersize"] = bytes(h)

h = bytearray(packet_header(0, 0, {32: le32(0), 36: le32(120)}))
struct.pack_into("<I", h, 12, 56)  # < 60 for version 0
FIXTURES["small_headersize"] = bytes(h)

# --- header payload size != 120 --------------------------------------------
h = bytearray(packet_header(0, 0, {32: le32(0), 36: le32(100)}))
FIXTURES["bad_payload_size"] = bytes(h) + b"\x00" * 100

# --- truncated file: header ok, payload short ------------------------------
full = lxf(VP_NTSC, DP_STEREO,
           [video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8)])
FIXTURES["trunc"] = full[: len(full) - 3]

# --- truncated packet header (header_size 60, only 30 bytes) ---------------
FIXTURES["trunc_header"] = full[: 8 + 30]

# --- header only, no packets ------------------------------------------------
FIXTURES["hdr_only"] = lxf(VP_NTSC, DP_STEREO, [])

# --- illegal packet type (2): skipped via FFERROR_REDO ----------------------
illegal = lxf(
    VP_NTSC, DP_STEREO,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
        packet_header(0, 2, {32: le32(0), 36: le32(4)}) + b"XXXX",
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"P" * 4),
    ],
)
FIXTURES["illegal_stream"] = illegal

# --- extended_size: file header as packet type 3 with tmp == 1 --------------
# read_header skips extended_size bytes AFTER the 120-byte payload.
h = packet_header(0, 3, {32: le32(1), 36: le32(120), 40: le32(8)})
payload = bytearray(120)
struct.pack_into("<I", payload, 40, VP_NTSC)
struct.pack_into("<I", payload, 116, DP_STEREO)
FIXTURES["extended_size"] = bytes(h) + bytes(payload) + b"\x00" * 8 + \
    video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8)

# --- non-tightly-packed PCM: audio_format high bits != low bits --------------
FIXTURES["not_tightly_packed"] = lxf(
    VP_NTSC, DP_STEREO,
    [audio_packet(16 | (17 << 6), 0b11, NTSC_TRACK16, b"A" * (2 * NTSC_TRACK16))],
)

# --- unsupported bit depth --------------------------------------------------
FIXTURES["bad_bits"] = lxf(
    VP_NTSC, DP_STEREO,
    [audio_packet(12 | (12 << 6), 0b11, NTSC_TRACK16, b"A" * (2 * NTSC_TRACK16))],
)

# --- audio track_size overflows the INT_MAX popcount check ------------------
FIXTURES["audio_overflow"] = lxf(
    VP_NTSC, DP_STEREO,
    [audio_packet(AUDIO_16, 0b11, 0x8000_0000, b"A" * 16)],
)

# --- audio sample count neither NTSC nor PAL: warning, guesses PAL ----------
FIXTURES["audio_odd_samples"] = lxf(
    VP_NTSC, DP_STEREO,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
        audio_packet(AUDIO_16, 0b11, 1000, b"A" * 2000),
    ],
)

# --- audio packet before any video packet (stream 1 first) ------------------
FIXTURES["audio_first"] = lxf(
    VP_NTSC, DP_STEREO,
    [
        audio_packet(AUDIO_16, 0b11, NTSC_TRACK16, b"A" * (2 * NTSC_TRACK16)),
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
    ],
)

# --- empty audio payload (track_size 0) -------------------------------------
FIXTURES["audio_empty"] = lxf(
    VP_NTSC, DP_STEREO,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8),
        audio_packet(AUDIO_16, 0b11, 0, b""),
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"P" * 4),
    ],
)

# --- video packet with VBI + metadata sections ------------------------------
FIXTURES["vbi_metadata"] = lxf(
    VP_NTSC, DP_STEREO,
    [
        video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8,
                     vbi=b"V" * 16, metadata=b"M" * 8),
        audio_packet(AUDIO_16, 0b11, NTSC_TRACK16, b"A" * (2 * NTSC_TRACK16)),
    ],
)

# --- ident not at offset 0: lxf_sync scans for it (probe fails, force) ------
FIXTURES["ident_offset"] = b"JUNK" + lxf(
    VP_NTSC, DP_STEREO,
    [video_packet(0 << 22, b"\x00\x00\x01\xb6" + b"I" * 8)],
)

# --- probe negative: ident only ---------------------------------------------
FIXTURES["ident_only"] = IDENT

# --- probe negative: wrong ident (probe fails, force) -----------------------
FIXTURES["wrong_ident"] = b"LEITCH\x00\x01" + b"\x00" * 64

# ffprobe needs -f lxf for these (probe score 0).
FORCED = {"wrong_ident", "ident_offset"}


def capture(path, name):
    # -fflags noparse: the packet list is the demuxer's raw output (the
    # MPEG-1/2 parser would otherwise rewrite the first packet's DTS).
    args = [find_ffprobe(), "-hide_banner", "-fflags", "noparse",
            "-show_format", "-show_streams", "-show_packets",
            "-show_data_hash", "md5"]
    if name in FORCED:
        args += ["-f", "lxf"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.lxf"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32))
        (HERE / f"{name}.lxf.hex").write_text(hextext + "\n")
        ref = capture(path, name)
        (HERE / f"{name}.lxf.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.lxf: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
