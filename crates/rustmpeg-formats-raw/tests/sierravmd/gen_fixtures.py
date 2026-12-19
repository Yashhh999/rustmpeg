#!/usr/bin/env python3
"""Craft the Sierra VMD fixtures + ffprobe references used by
tests/oracle_argo_cvg_wsvqa_vmd.rs.

libavformat/sierravmd.c has no muxer in FFmpeg 9.1, so the inputs are built
from the header/index logic and checked against real ffprobe 9.1 output:

    ffprobe -hide_banner -show_format -show_streams -show_packets <file>.vmd

Layout (little endian):
    0x000  0x330-byte header (width@12, height@14, blocks@18, rate@804,
           block_align@806, sound buffers@808, channel flags@811,
           frame table offset@812)
    0x330  frame_count * 6-byte index entries (offset at +2)
    ...    frame_count * frames_per_block * 16-byte frame records
    ...    frame payloads

Run from the crate root:  python tests/sierravmd/gen_fixtures.py
"""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.join(os.environ.get('TEMP', '/tmp'), 'opencode', 'w228_fmt', 'sierravmd')
FFPROBE = 'ffprobe'
VMD_HEADER_SIZE = 0x330


def payload(n, seed=0):
    return bytes(((seed + i) * 29 + 3) & 0xFF for i in range(n))


def vmd(blocks, width=64, height=32, rate=22050, block_align=1,
        sound_buffers=2, chflags=0, indeo3=False, frames_per_block=2):
    hdr = bytearray(VMD_HEADER_SIZE)
    struct.pack_into('<H', hdr, 0, VMD_HEADER_SIZE - 2)
    struct.pack_into('<H', hdr, 6, len(blocks))
    struct.pack_into('<H', hdr, 12, width)
    struct.pack_into('<H', hdr, 14, height)
    struct.pack_into('<H', hdr, 18, frames_per_block)
    if indeo3:
        hdr[24:27] = b'iv3'
    struct.pack_into('<H', hdr, 804, rate)
    struct.pack_into('<H', hdr, 806, block_align)
    struct.pack_into('<H', hdr, 808, sound_buffers)
    hdr[811] = chflags
    struct.pack_into('<I', hdr, 812, VMD_HEADER_SIZE)

    toc = bytearray()
    records = bytearray()
    data = bytearray()
    base = VMD_HEADER_SIZE + 6 * len(blocks) + 16 * frames_per_block * len(blocks)
    for block in blocks:
        toc += b'\x00\x00' + struct.pack('<I', base + len(data))
        for j in range(frames_per_block):
            if j < len(block):
                typ, size, body = block[j]
            else:
                typ, size, body = 0, 0, b''
            rec = bytearray(16)
            rec[0] = typ
            rec[1] = 0x5A
            struct.pack_into('<I', rec, 2, size)
            for k in range(10):
                rec[6 + k] = (0xA0 + k + typ) & 0xFF
            records += rec
            data += body
    return bytes(hdr) + bytes(toc) + bytes(records) + bytes(data)


def audio(size, seed):
    return (1, size, payload(size, seed))


def video(size, seed):
    return (2, size, payload(size, seed))


CASES = {
    'vmd_av': vmd([[video(100, 1), audio(50, 2)],
                   [video(80, 3), audio(40, 4)]]),
    # block_align field 0xFFFE (-2) -> 16-bit, 2; channel flags 0x80 -> stereo.
    'vmd_stereo16': vmd([[audio(64, 5)]], rate=44100, block_align=0xFFFE,
                        chflags=0x80),
    # Shivers 2 stereo: block align is doubled for the layout.
    'vmd_shivers2': vmd([[audio(32, 6)]], rate=22050, block_align=4,
                        chflags=0x02),
    # Indeo 3 video: dimensions above 320 are halved; type 2 records are
    # not copied into the packet.
    'vmd_indeo3': vmd([[video(60, 7), audio(20, 8)]], width=640, height=400,
                      indeo3=True),
    # No video geometry -> audio only.
    'vmd_audio_only': vmd([[audio(24, 9)]], width=0, height=0),
    # No sample rate -> video only.
    'vmd_video_only': vmd([[video(36, 10)]], rate=0),
    # Neither stream -> AVERROR_INVALIDDATA.
    'vmd_invalid': vmd([[video(16, 11)]], width=0, height=0, rate=0),
    # sound_buffers == 0 makes the audio pts alternate 0, -1, 0, -1...
    'vmd_sound0': vmd([[audio(8, 12)], [audio(8, 13)], [audio(8, 14)]],
                      sound_buffers=0),
}


def write_hex(path, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(path, 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


def reference(name, filename):
    r = subprocess.run(
        [FFPROBE, '-hide_banner', '-show_format', '-show_streams',
         '-show_packets', filename],
        capture_output=True)
    with open(os.path.join(HERE, name + '.vmd.ffprobe.txt'), 'w', newline='\n') as f:
        f.write(r.stdout.decode(errors='replace'))
        f.write(f'[rc={r.returncode}]\n')
        f.write('[stderr]\n')
        f.write(r.stderr.decode(errors='replace'))


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    for name, data in CASES.items():
        path = os.path.join(SCRATCH, name + '.vmd')
        with open(path, 'wb') as f:
            f.write(data)
        write_hex(os.path.join(HERE, name + '.vmd.hex'), data)
        reference(name, path)
        print(f'{name}: {len(data)} bytes')


if __name__ == '__main__':
    sys.exit(main())
