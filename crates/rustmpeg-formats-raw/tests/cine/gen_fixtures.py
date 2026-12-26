#!/usr/bin/env python3
"""Assemble the Phantom Cine fixtures used by tests/oracle_raw_cinedec.rs.

CINE has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/cinedec.c (release/9.1). Run this from tests/cine/ with
ffprobe 9.1 on PATH to (re)write the committed *.cine.hex inputs and
*.cine.ffprobe.txt references:

    python gen_fixtures.py

Layout (all little-endian):
  CINEFILEHEADER (44 bytes) at 0
  BITMAPINFOHEADER (40 bytes) at OffImageHeader
  SETUP (6888 bytes) at OffSetup
  image offset table (ImageCount * u64) at OffImageOffsets
  images: u32 n (>=8), n-8 header bytes, u32 size, size payload bytes
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
HEADER_SIZE = 0x2C  # 44
BITMAP_SIZE = 40
SETUP_SIZE = 6888  # covers crop_bottom at offset 6884
SETUP_LEN = 0x1AE8  # 6888, >= 0x163C

CC_RGB = 0
CC_LEAD = 1
CC_UNINT = 2

BMP_RGB = 0
BI_PACKED = 0x100

CFA_BAYER = 3
CFA_BAYERFLIP = 4
CFA_BAYERFLIPB = 5
CFA_BAYERFLIPH = 6


def cine_header(compression, version, image_count, off_image_header, off_setup,
                off_image_offsets):
    h = bytearray(HEADER_SIZE)
    h[0:2] = b"CI"
    struct.pack_into("<H", h, 2, HEADER_SIZE)
    struct.pack_into("<H", h, 4, compression)
    struct.pack_into("<H", h, 6, version)
    struct.pack_into("<I", h, 8, 0)              # FirstMovieImage
    struct.pack_into("<I", h, 12, image_count)   # TotalImageCount
    struct.pack_into("<I", h, 16, 0)             # FirstImageNumber
    struct.pack_into("<I", h, 20, image_count)   # ImageCount
    struct.pack_into("<I", h, 24, off_image_header)
    struct.pack_into("<I", h, 28, off_setup)
    struct.pack_into("<I", h, 32, off_image_offsets)
    struct.pack_into("<Q", h, 36, 0)             # TriggerTime
    return bytes(h)


def bitmap_info(width, height, bit_count, compression):
    b = bytearray(BITMAP_SIZE)
    struct.pack_into("<I", b, 0, BITMAP_SIZE)  # biSize
    struct.pack_into("<I", b, 4, width)
    struct.pack_into("<I", b, 8, height)
    struct.pack_into("<H", b, 12, 1)           # biPlanes
    struct.pack_into("<H", b, 14, bit_count)
    struct.pack_into("<I", b, 16, compression)  # biCompression
    struct.pack_into("<I", b, 20, 0)           # biSizeImage
    return bytes(b)


def setup(frame_rate=30, cfa=0, bits_per_coded_sample=8, bflipv=0,
          length=SETUP_LEN, camera_version=0, firmware_version=0,
          software_version=0, recording_timezone=0, brightness=0, contrast=0,
          gamma=0, wbgain_r=1.0, wbgain_b=1.0, shutter_ns=0, description=b"",
          enable_crop=0, crop_left=0, crop_top=0, crop_right=0, crop_bottom=0):
    s = bytearray(SETUP_SIZE)
    struct.pack_into("<H", s, 140, 0x5453)  # "ST"
    struct.pack_into("<H", s, 142, length)
    struct.pack_into("<I", s, 760, bflipv)
    struct.pack_into("<I", s, 768, frame_rate)
    struct.pack_into("<I", s, 792, camera_version)
    struct.pack_into("<I", s, 796, firmware_version)
    struct.pack_into("<I", s, 800, software_version)
    struct.pack_into("<I", s, 804, recording_timezone)
    struct.pack_into("<I", s, 808, cfa)
    struct.pack_into("<I", s, 812, brightness)
    struct.pack_into("<I", s, 816, contrast)
    struct.pack_into("<I", s, 820, gamma)
    struct.pack_into("<f", s, 852, wbgain_r)
    struct.pack_into("<f", s, 856, wbgain_b)
    struct.pack_into("<I", s, 896, bits_per_coded_sample)
    struct.pack_into("<I", s, 1568, shutter_ns)
    desc = description[:4095] + b"\x00"  # NUL-terminate within the 4096 field
    s[1596:1596 + len(desc)] = desc
    struct.pack_into("<I", s, 6868, enable_crop)
    struct.pack_into("<I", s, 6872, crop_left)
    struct.pack_into("<I", s, 6876, crop_top)
    struct.pack_into("<I", s, 6880, crop_right)
    struct.pack_into("<I", s, 6884, crop_bottom)
    return bytes(s)


def image(header_body=b"", payload=b""):
    n = 8 + len(header_body)
    return struct.pack("<I", n) + header_body + struct.pack("<I", len(payload)) + payload


def pattern(n, seed=0):
    return bytes((i + seed) & 0xFF for i in range(n))


def assemble(frames, compression=CC_RGB, version=1, width=16, height=8,
             bit_count=8, bitmap_compression=BMP_RGB, setup_kwargs=None,
             truncate_offsets=None, neg_offset=False):
    """frames: list of (header_body, payload). Offsets table + images appended.

    truncate_offsets: if set, cut the file after that many u64 offset entries
    (used for the EOF-offset error case).
    neg_offset: store a negative (top-bit-set) first offset.
    """
    setup_kwargs = setup_kwargs or {}
    off_image_header = HEADER_SIZE
    off_setup = off_image_header + BITMAP_SIZE
    off_image_offsets = off_setup + SETUP_SIZE

    pos = off_image_offsets + len(frames) * 8
    offsets = []
    image_data = b""
    for header_body, payload in frames:
        offsets.append(pos)
        img = image(header_body, payload)
        image_data += img
        pos += len(img)

    if neg_offset:
        offsets[0] = 0x8000000000000000

    header = cine_header(compression, version, len(frames), off_image_header,
                         off_setup, off_image_offsets)
    bitmap = bitmap_info(width, height, bit_count, bitmap_compression)
    st = setup(**setup_kwargs)
    table = b"".join(struct.pack("<Q", o) for o in offsets)
    data = header + bitmap + st + table + image_data
    if truncate_offsets is not None:
        data = data[: off_image_offsets + truncate_offsets * 8]
    return data


def payload_for(bit_count, width=16, height=8, seed=0):
    n = width * height * (bit_count // 8)
    return pattern(n, seed)


def build(name):
    if name == "cine_gray8":
        return assemble([(b"", payload_for(8, seed=1)),
                         (b"", payload_for(8, seed=2))])
    if name == "cine_gray16":
        return assemble([(b"", payload_for(16))], bit_count=16)
    if name == "cine_bgr24":
        return assemble([(b"", payload_for(24))], bit_count=24)
    if name == "cine_bgr48":
        return assemble([(b"", payload_for(48))], bit_count=48)
    if name == "cine_bayer_gbrg8":
        return assemble([(b"", payload_for(8))], compression=CC_UNINT,
                        bit_count=8, setup_kwargs={"cfa": CFA_BAYER})
    if name == "cine_bayer_rggb16":
        return assemble([(b"", payload_for(16))], compression=CC_UNINT,
                        bit_count=16, setup_kwargs={"cfa": CFA_BAYERFLIP})
    if name == "cine_bayer_grbg8":
        return assemble([(b"", payload_for(8))], compression=CC_UNINT,
                        bit_count=8, setup_kwargs={"cfa": CFA_BAYERFLIPB})
    if name == "cine_bayer_bggr16":
        return assemble([(b"", payload_for(16))], compression=CC_UNINT,
                        bit_count=16, setup_kwargs={"cfa": CFA_BAYERFLIPH})
    if name == "cine_bit":
        # BI_PACKED: vflip=1, bFlipV=0 -> no extradata, codec tag BIT\0.
        return assemble([(b"", payload_for(8))], bitmap_compression=BI_PACKED,
                        bit_count=8, setup_kwargs={"bflipv": 0})
    if name == "cine_no_bottomup":
        # BMP_RGB: vflip=0, bFlipV=1 -> no extradata (XOR false).
        return assemble([(b"", payload_for(8))], setup_kwargs={"bflipv": 1})
    if name == "cine_bit_bottomup":
        # BI_PACKED: vflip=1, bFlipV=1 -> "BottomUp" extradata.
        return assemble([(b"", payload_for(8))], bitmap_compression=BI_PACKED,
                        bit_count=8, setup_kwargs={"bflipv": 1})
    if name == "cine_metadata":
        return assemble(
            [(b"", payload_for(8))],
            setup_kwargs={
                "camera_version": 1, "firmware_version": 2,
                "software_version": 3, "recording_timezone": 4,
                "brightness": 5, "contrast": 6, "gamma": 7,
                "wbgain_r": 1.5, "wbgain_b": 2.25,
                "shutter_ns": 1000,
                "description": b"Phantom Cine test fixture",
                "enable_crop": 1, "crop_left": 2, "crop_top": 3,
                "crop_right": 4, "crop_bottom": 5,
            })
    if name == "cine_multi":
        # 3 frames, 8-byte image header body (n=16), varying payload sizes.
        return assemble([
            (b"\xAA" * 8, payload_for(8, seed=1)),
            (b"\xBB" * 8, payload_for(8, seed=2)[:64]),
            (b"\xCC" * 8, payload_for(8, seed=3)[:200]),
        ])
    if name == "cine_zero_frames":
        return assemble([], )
    if name == "cine_version0":
        return assemble([(b"", payload_for(8))], version=0)
    if name == "cine_bad_planes":
        data = bytearray(assemble([(b"", payload_for(8))]))
        struct.pack_into("<H", data, HEADER_SIZE + 12, 2)  # biPlanes=2
        return bytes(data)
    if name == "cine_bad_bitcount":
        data = bytearray(assemble([(b"", payload_for(8))]))
        struct.pack_into("<H", data, HEADER_SIZE + 14, 32)  # biBitCount=32
        return bytes(data)
    if name == "cine_bad_compression":
        data = bytearray(assemble([(b"", payload_for(8))]))
        struct.pack_into("<I", data, HEADER_SIZE + 16, 0x200)  # unknown
        return bytes(data)
    if name == "cine_short_setup":
        return assemble([(b"", payload_for(8))],
                        setup_kwargs={"length": 0x100})
    if name == "cine_bad_setup_marker":
        data = bytearray(assemble([(b"", payload_for(8))]))
        struct.pack_into("<H", data, HEADER_SIZE + BITMAP_SIZE + 140, 0x0000)
        return bytes(data)
    if name == "cine_lead":
        return assemble([(b"", payload_for(8))], compression=CC_LEAD)
    if name == "cine_bad_cfa":
        return assemble([(b"", payload_for(8))], compression=CC_UNINT,
                        setup_kwargs={"cfa": 0})
    if name == "cine_bad_cfa2":
        return assemble([(b"", payload_for(8))], compression=CC_UNINT,
                        setup_kwargs={"cfa": 1})
    if name == "cine_eof_offsets":
        # ImageCount=2 but the file ends after a single offset entry.
        return assemble([(b"", payload_for(8)), (b"", payload_for(8))],
                        truncate_offsets=1)
    if name == "cine_neg_offset":
        return assemble([(b"", payload_for(8))], neg_offset=True)
    if name == "cine_pkt_n_lt8":
        # Valid header/index, but the image's n field is 4 (< 8).
        off = HEADER_SIZE + BITMAP_SIZE + SETUP_SIZE + 8
        data = bytearray(assemble([(b"", payload_for(8))]))
        struct.pack_into("<I", data, off, 4)  # n = 4
        return bytes(data)
    if name == "cine_pkt_short":
        # One frame declares 100 payload bytes but only 10 are present.
        data = bytearray(assemble([(b"", payload_for(8))]))
        off = HEADER_SIZE + BITMAP_SIZE + SETUP_SIZE + 8
        struct.pack_into("<I", data, off + 4, 100)  # size = 100
        del data[off + 8 + 10:]  # keep only 10 payload bytes
        return bytes(data)
    if name == "cine_empty":
        return b""
    if name == "cine_trunc":
        return b"CI"
    raise KeyError(name)


FIXTURES = [
    "cine_gray8", "cine_gray16", "cine_bgr24", "cine_bgr48",
    "cine_bayer_gbrg8", "cine_bayer_rggb16", "cine_bayer_grbg8",
    "cine_bayer_bggr16", "cine_bit", "cine_no_bottomup", "cine_bit_bottomup",
    "cine_metadata", "cine_multi", "cine_zero_frames",
    "cine_version0", "cine_bad_planes", "cine_bad_bitcount",
    "cine_bad_compression", "cine_short_setup", "cine_bad_setup_marker",
    "cine_lead", "cine_bad_cfa", "cine_bad_cfa2", "cine_eof_offsets",
    "cine_neg_offset", "cine_pkt_n_lt8", "cine_pkt_short",
    "cine_empty", "cine_trunc",
]


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-f", "cine", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
        text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


def main():
    for name in FIXTURES:
        data = build(name)
        path = HERE / f"{name}.cine"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.cine.hex").write_text(hextext + "\n")
        ref = capture(path)
        (HERE / f"{name}.cine.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.cine: {len(data)} bytes, ffprobe rc={rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
