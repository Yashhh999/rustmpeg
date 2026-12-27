#!/usr/bin/env python3
"""Assemble the DHAV fixtures used by tests/oracle_raw_dhav.rs.

DHAV has no muxer in FFmpeg 9.1, so every file is crafted from the chunk
layout of libavformat/dhav.c. Run this from tests/dhav/ with ffprobe 9.1 on
PATH to (re)write the committed *.hex inputs and *.ffprobe.txt references:

    python gen_fixtures.py

Chunk layout (little-endian except the "DHAV" tag):

  [0..4)     "DHAV"
  [4..5)     type: 0xfd video key, 0xfc video non-key, 0xf0 audio,
             0xf1 skip
  [5..6)     subtype
  [6..7)     channel
  [7..8)     frame subnumber
  [8..12)    frame number
  [12..16)   frame length (total chunk size incl. the 8-byte footer)
  [16..20)   packed date
  [20..22)   timestamp (ms within the second)
  [22..23)   extension length
  [23..24)   checksum
  [24..)     extension records
  [..)       payload
  [..+8)     "dhav" + frame length

Extension records: 0x80/0x82 video width/height, 0x81 video codec/fps,
0x83/0x8c audio channels/codec/sample-rate index, the rest are skipped.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def pack_date(year, month, day, hour, minute, sec):
    return (((year - 2000) << 26) | (month << 22) | (day << 17)
            | (hour << 12) | (minute << 6) | sec)


def ext_video(width, height, codec, fps):
    # 0x82: skip 3, width u16le, height u16le (8 bytes)
    # 0x81: skip 1, video_codec u8, frame_rate u8 (4 bytes)
    return (bytes([0x82, 0, 0, 0]) + struct.pack("<HH", width, height)
            + bytes([0x81, 0, codec, fps]))


def ext_video_80(width8, height8, codec, fps):
    # 0x80: skip 1, width = 8 * u8, height = 8 * u8 (4 bytes)
    return (bytes([0x80, 0, width8, height8])
            + bytes([0x81, 0, codec, fps]))


def ext_audio(channels, codec, rate_index):
    # 0x83: audio_channels u8, audio_codec u8, sample_rate index u8 (4 bytes)
    return bytes([0x83, channels, codec, rate_index])


def ext_audio_8c(channels, codec, rate_index):
    # 0x8c: skip 1, audio_channels u8, audio_codec u8, index u8, skip 3 (8 bytes)
    return bytes([0x8c, 0, channels, codec, rate_index, 0, 0, 0])


def chunk(typ, subtype=0, channel=0, frame_number=0, date=0, timestamp=0,
          ext=b"", payload=b"", footer_val=None, frame_length=None):
    if frame_length is None:
        frame_length = 24 + len(ext) + len(payload) + 8
    hdr = b"DHAV" + bytes([typ, subtype, channel, 0])
    hdr += struct.pack("<I", frame_number)
    hdr += struct.pack("<I", frame_length)
    hdr += struct.pack("<I", date)
    hdr += struct.pack("<H", timestamp)
    hdr += bytes([len(ext), 0])  # ext_length, checksum
    body = hdr + ext + payload
    if footer_val is None:
        footer_val = frame_length
    body += b"dhav" + struct.pack("<I", footer_val)
    return body


D = pack_date(2023, 11, 14, 22, 13, 20)
D2 = pack_date(2023, 11, 14, 22, 13, 25)
V = ext_video(320, 240, 2, 25)       # H.264 320x240 25fps
A = ext_audio(1, 0x0e, 0)            # PCM A-law 8000 Hz mono
VID = b"\x00\x00\x00\x01\x65" + b"V" * 11
VID_P = b"\x00\x00\x00\x01\x41" + b"P" * 11
AUD = b"A" * 10

FIXTURES = {
    # video key + audio + video non-key: streams, pts, key flags, pos, duration
    "basic": chunk(0xfd, 0, 0, 0, D, 0, V, VID)
             + chunk(0xf0, 0, 0, 0, D, 0, A, AUD)
             + chunk(0xfc, 0, 0, 1, D, 40, V, VID_P),
    # 0x400-byte "DAHUA" file header, chunks after it
    "dahua": (lambda h: bytes(h) + chunk(0xfd, 0, 0, 0, D, 0, V, VID)
              + chunk(0xfc, 0, 0, 1, D, 40, V, VID_P))(
                  bytearray(b"DAHUA" + b"\x00" * (0x400 - 5))),
    # 0xf1 chunk is transparently skipped
    "f1_skip": chunk(0xfd, 0, 0, 0, D, 0, V, VID)
               + chunk(0xf1, 0, 0, 0, D, 0, b"", b"SKIPME")
               + chunk(0xfc, 0, 0, 1, D, 40, V, VID_P),
    # footer truncated: the payload is intact, then EOF
    "trunc": chunk(0xfd, 0, 0, 0, D, 0, V, VID)[:-5],
    # payload truncated: short packet, CORRUPT flag
    "trunc_payload": chunk(0xfd, 0, 0, 0, D, 0, V, VID)[:-10],
    # frame_length < 24 -> AVERROR_INVALIDDATA
    "small_framelen": chunk(0xfd, 0, 0, 0, D, 0, V, b"V" * 4, frame_length=20),
    # unknown extension type: skips the rest of the header, no parameters
    "unknown_ext": chunk(0xfd, 0, 0, 0, D, 0,
                         bytes([0x99]) + b"\x00" * 10 + V, VID),
    # audio only
    "audio_only": chunk(0xf0, 0, 0, 0, D, 0, A, AUD),
    # unknown video codec -> AV_CODEC_ID_NONE
    "unknown_vcodec": chunk(0xfd, 0, 0, 0, D, 0, ext_video(320, 240, 0x99, 25), VID),
    # unknown audio codec -> AV_CODEC_ID_NONE
    "unknown_acodec": chunk(0xf0, 0, 0, 0, D, 0, ext_audio(1, 0x99, 0), AUD),
    # sample-rate index out of range -> 8000 default
    "bad_srate_idx": chunk(0xf0, 0, 0, 0, D, 0, ext_audio(1, 0x0e, 200), AUD),
    # garbage prefix, no footers: the resync scan finds the first chunk
    "garbage_prefix": b"GARBAGE!" + b"\x00" * 8
                      + chunk(0xfd, 0, 0, 0, D, 0, V, VID, footer_val=0)
                      + chunk(0xfc, 0, 0, 1, D, 40, V, VID_P, footer_val=0),
    # garbage prefix with footers: the index walk lands on the second chunk
    "index_walk": b"GARBAGE!" + b"\x00" * 8
                  + chunk(0xfd, 0, 0, 0, D, 0, V, VID)
                  + chunk(0xfd, 0, 0, 1, D, 40, V, VID_P),
    # probe type bytes
    "probe_f0": chunk(0xf0, 0, 0, 0, D, 0, A, AUD),
    "probe_f1": chunk(0xf1, 0, 0, 0, D, 0, b"", b"SKIPME"),
    "probe_fc": chunk(0xfc, 0, 0, 0, D, 0, V, VID),
    "probe_bad": chunk(0x00, 0, 0, 0, D, 0, V, VID),
    # 0x80 extension: width/height are 8 * byte
    "ext_80": chunk(0xfd, 0, 0, 0, D, 0, ext_video_80(40, 30, 2, 25), VID),
    # 0x8c extension: audio parameters
    "ext_8c": chunk(0xf0, 0, 0, 0, D, 0, ext_audio_8c(1, 0x0e, 0), AUD),
    # skip-only extension types followed by the real ones
    "ext_skip": chunk(0xfd, 0, 0, 0, D, 0,
                      bytes([0x88]) + b"\x00" * 7
                      + bytes([0x91]) + b"\x00" * 7
                      + bytes([0x9a]) + b"\x00" * 7
                      + bytes([0xb3]) + b"\x00" * 7
                      + bytes([0x84]) + b"\x00" * 3
                      + bytes([0x96]) + b"\x00" * 3
                      + bytes([0xb4]) + b"\x00" * 3
                      + V, VID),
    # two chunks 5 s apart: get_duration() = 5000 ms
    "duration": chunk(0xfd, 0, 0, 0, D, 0, V, VID)
                + chunk(0xfc, 0, 0, 1, D2, 40, V, VID_P),
    # timestamp wraps past 65535: diff = 5 - 65530 + 65535 = 10 ms
    "pts_wrap": chunk(0xfd, 0, 0, 0, D, 65530, V, VID)
                + chunk(0xfc, 0, 0, 1, D, 5, V, VID_P),
    # zero timestamp delta: falls back to the frame number (25 frames @ 25 fps
    # -> 1000 ms)
    "pts_framenum": chunk(0xfd, 0, 0, 0, D, 0, V, VID)
                    + chunk(0xfc, 0, 0, 25, D, 0, V, VID_P),
}

# probe_bad does not start with DAHUA/DHAV+type: forced -f dhav.
# garbage_prefix/index_walk start with garbage: forced -f dhav.
FORCED = {"probe_bad", "garbage_prefix", "index_walk"}


def capture(path, name):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5", "-fflags", "noparse"]
    if name in FORCED:
        args += ["-f", "dhav"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.dav"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32))
        (HERE / f"{name}.dav.hex").write_text(hextext + "\n")
        ref = capture(path, name)
        (HERE / f"{name}.dav.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.dav: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
