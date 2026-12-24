# Regenerates the ID3v2-payload FLAC oracle fixtures in this directory.
# Not built by cargo; run from this directory with Python 3:
#
#     python generate_id3v2.py
#
# It only performs container surgery on the existing fixtures:
# * id3_nometa.flac carries a STREAMINFO-only FLAC after a 73-byte ID3v2.4 tag
#   (id3_v23_full / id3_v22 / id3_v24_zlib use that FLAC as the audio payload),
# * id3_tags.flac carries the complete FLAC (VorbisComment + padding) after a
#   180-byte ID3v2.3 tag (id3_discard_extra uses that FLAC as the payload),
# * fixtures/oracle_pic.flac carries the 16x16 PNG used for the APIC/PIC frames.
#
# The matching *.ffprobe.txt oracle files are captured with the reference
# ffprobe 9.1 (see README.md):
#
#     ffprobe -v error -show_format -show_streams -show_chapters -show_packets \
#         <file>.flac > <file>.ffprobe.txt
#     ffprobe -v error -fflags +legacy_id3v2_comm_keys \
#         -show_format -show_streams -show_chapters -show_packets \
#         id3_v23_full.flac > id3_v23_full_legacy.ffprobe.txt

import pathlib
import struct
import zlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def parse_flac_blocks(b):
    assert b[:4] == b'fLaC'
    p = 4
    blocks = []
    while True:
        h = b[p]
        size = (b[p + 1] << 16) | (b[p + 2] << 8) | b[p + 3]
        blocks.append((h & 0x7f, h & 0x80 != 0, b[p + 4:p + 4 + size]))
        p += 4 + size
        if h & 0x80:
            break
    return blocks, b[p:]


def syncsafe(n):
    return bytes([(n >> 21) & 0x7f, (n >> 14) & 0x7f, (n >> 7) & 0x7f, n & 0x7f])


def id3_tag(version, flags, frames, footer=False):
    body = b''.join(frames)
    v = b'ID3' + bytes([version, 0, flags]) + syncsafe(len(body)) + body
    if footer:
        v += b'3DI' + bytes([version, 0, flags]) + syncsafe(len(body))
    return v


def frame23(fid, body):
    return fid + struct.pack('>I', len(body)) + b'\x00\x00' + body


def frame24(fid, body, flags=0):
    return fid + syncsafe(len(body)) + struct.pack('>H', flags) + body


def frame22(fid, body):
    n = len(body)
    return fid + bytes([(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff]) + body


# --- extract the 16x16 PNG from the existing picture fixture ---
pic_bytes = (ROOT / 'fixtures' / 'oracle_pic.flac').read_bytes()
blocks, _ = parse_flac_blocks(pic_bytes)
pic_body = next(b for t, _, b in blocks if t == 6)
p = 0
_ptype, mlen = struct.unpack('>II', pic_body[p:p + 8])
p += 8 + mlen
dlen = struct.unpack('>I', pic_body[p:p + 4])[0]
p += 4 + dlen + 16
plen = struct.unpack('>I', pic_body[p:p + 4])[0]
p += 4
png = pic_body[p:p + plen]
assert png[:8] == b'\x89PNG\r\n\x1a\n'

base_nometa = (HERE / 'id3_nometa.flac').read_bytes()
si_only_flac = base_nometa[base_nometa.find(b'fLaC'):]
base_tags = (HERE / 'id3_tags.flac').read_bytes()
full_flac = base_tags[base_tags.find(b'fLaC'):]

# ---------------- id3_v23_full.flac ----------------
chap1 = (b'chp1\x00' + struct.pack('>II', 0, 1000) + b'\x00' * 8
         + frame23(b'TIT2', b'\x00Chapter One') + frame23(b'TALB', b'\x00Chap Album'))
chap2 = (b'chp2\x00' + struct.pack('>II', 1000, 2000) + b'\x00' * 8
         + frame23(b'TIT2', b'\x00Chapter Two'))
apic23 = b'\x00' + b'image/png\x00' + b'\x03' + b'Front cover\x00' + png
priv23 = b'com.example.owner\x00' + bytes([1, 2, 0x41, 0x5c, 0x7e, 0x7f])
frames = [
    frame23(b'TIT2', b'\x00Id3 Title'),
    frame23(b'TPE1', b'\x00Id3 Artist'),
    frame23(b'TALB', b'\x00Id3 Album'),
    frame23(b'TCON', b'\x00(17)'),
    frame23(b'TRCK', b'\x007'),
    frame23(b'TYER', b'\x002024'),
    frame23(b'TDAT', b'\x001503'),
    frame23(b'TIME', b'\x001122'),
    frame23(b'TXXX', b'\x00MYKEY\x00myval'),
    frame23(b'COMM', b'\x00engdesc\x00the comment'),
    frame23(b'USLT', b'\x00eng\x00la la'),
    frame23(b'PRIV', priv23),
    frame23(b'APIC', apic23),
    frame23(b'CHAP', chap1),
    frame23(b'CHAP', chap2),
]
(HERE / 'id3_v23_full.flac').write_bytes(id3_tag(3, 0, frames) + si_only_flac)

# ---------------- id3_v22.flac ----------------
pic22 = b'\x00' + b'PNG' + b'\x03' + b'Cover (front)\x00' + png
frames22 = [
    frame22(b'TT2', b'\x00V22 Title'),
    frame22(b'TP1', b'\x00V22 Artist'),
    frame22(b'TAL', b'\x00V22 Album'),
    frame22(b'TCO', b'\x00(9)'),
    frame22(b'TRK', b'\x003'),
    frame22(b'COM', b'\x00eng\x00v22 comment'),
    frame22(b'PIC', pic22),
]
(HERE / 'id3_v22.flac').write_bytes(id3_tag(2, 0, frames22) + si_only_flac)

# ---------------- id3_v24_zlib.flac ----------------
text_title = b'\x03Zlib Title'
z_title = zlib.compress(text_title, 9)
title_payload = struct.pack('>I', len(text_title)) + z_title
text_artist = b'\x00Unsync Artist'
z_artist = zlib.compress(text_artist, 9)
unsynced = bytearray()
for b in z_artist:
    unsynced.append(b)
    if b == 0xff:
        unsynced.append(0)
artist_payload = struct.pack('>I', len(text_artist)) + bytes(unsynced)
big_value = b'X' * 190
frames24 = [
    frame24(b'TIT2', title_payload, 0x0009),         # DATALEN | COMPRESSION
    frame24(b'TPE1', artist_payload, 0x000b),       # DATALEN | UNSYNCH | COMPRESSION
    frame24(b'TPE2', b'\x00A\xff\x00B', 0x0002),    # frame-level unsynchronisation
    frame24(b'TCON', b'\x00(0)'),                   # ISO-8859 "(0)" -> Blues
    frame24(b'TDRC', b'\x032024-03-15'),
    frame24(b'TXXX', b'\x03KEY\x00val\x00'),
    frame24(b'TXXX', b'\x03BIG\x00' + big_value + b'\x00'),
    frame24(b'PRIV', b'zlib.owner\x00' + bytes([0x00, 0x20, 0x7f])),
]
(HERE / 'id3_v24_zlib.flac').write_bytes(id3_tag(4, 0x10, frames24, footer=True) + si_only_flac)

# ---------------- id3_discard_extra.flac ----------------
frames4 = [
    frame23(b'TIT2', b'\x00Discarded Title'),
    frame23(b'TXXX', b'\x00DISCARDKEY\x00discardval'),
    frame23(b'PRIV', b'priv.owner\x00' + bytes([0x41, 0x5c, 0x00])),
    frame23(b'APIC', b'\x00image/png\x00\x03\x00' + png),
    frame23(b'CHAP', b'chapA\x00' + struct.pack('>II', 0, 1500) + b'\x00' * 8
            + frame23(b'TIT2', b'\x00Discard Chapter')),
]
(HERE / 'id3_discard_extra.flac').write_bytes(id3_tag(3, 0, frames4) + full_flac)
print('fixtures written to', HERE)
