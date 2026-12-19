#!/usr/bin/env python3
"""Craft the Westwood VQA fixtures + ffprobe references used by
tests/oracle_argo_cvg_wsvqa_vmd.rs.

libavformat/westwood_vqa.c has no muxer in FFmpeg 9.1, so the inputs are
built from the header/chunk logic and checked against real ffprobe 9.1
output:

    ffprobe -hide_banner -show_format -show_streams -show_packets <file>.vqa

Layout (all big endian chunk headers):
    0   "FORM" u32 size "WVQA"
    12  "VQHD" u32 42 <42-byte VQA header>
    62  chunks ... one of them "FINF", then data chunks

Run from the crate root:  python tests/wsvqa/gen_fixtures.py
"""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.join(os.environ.get('TEMP', '/tmp'), 'opencode', 'w228_fmt', 'wsvqa')
FFPROBE = 'ffprobe'


def payload(n, seed=0):
    return bytes(((seed + i) * 53 + 7) & 0xFF for i in range(n))


def vqa(chunks, version=2, frames=3, width=320, height=200, fps=15,
        rate=22050, channels=1, bps=8, vector_width=4, vector_height=4,
        colors=0):
    header = bytearray(42)
    struct.pack_into('<H', header, 0, version)
    struct.pack_into('<H', header, 4, frames)
    struct.pack_into('<H', header, 6, width)
    struct.pack_into('<H', header, 8, height)
    header[12] = fps
    header[10] = vector_width
    header[11] = vector_height
    header[13] = 0  # partial_count
    header[14] = (colors >> 8) & 0xFF
    header[15] = colors & 0xFF
    struct.pack_into('<H', header, 24, rate)
    header[26] = channels & 0xFF
    header[27] = bps & 0xFF
    body = b'WVQA' + b'VQHD' + struct.pack('>I', 42) + bytes(header)
    for tag, data in chunks:
        body += tag + struct.pack('>I', len(data)) + data
        if len(data) & 1:
            body += b'\0'
    return b'FORM' + struct.pack('>I', len(body)) + body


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
    with open(os.path.join(HERE, name + '.vqa.ffprobe.txt'), 'w', newline='\n') as f:
        f.write(r.stdout.decode(errors='replace'))
        f.write(f'[rc={r.returncode}]\n')
        f.write('[stderr]\n')
        f.write(r.stderr.decode(errors='replace'))


FINF = b'FINF'
CASES = {
    # SND2 (ADPCM IMA WS, extradata = version) + VQFR video packets.
    'wsvqa_snd2': vqa([(FINF, b''),
                       (b'SND2', payload(16, 1)),
                       (b'VQFR', payload(10, 2)),
                       (b'SND2', payload(9, 3)),
                       (b'VQFR', payload(4, 4))]),
    # SND0 with 16 bps -> PCM S16LE, stereo 44.1 kHz header.
    'wsvqa_snd0_16': vqa([(FINF, b''),
                          (b'SND0', payload(12, 5)),
                          (b'SND0', payload(8, 6))],
                         rate=44100, channels=2, bps=16),
    # SND1: duration = u16le(payload[0..2]) / channels, mono here.
    'wsvqa_snd1': vqa([(FINF, b''),
                       (b'SND1', struct.pack('<H', 100) + payload(6, 7))],
                      rate=11025),
    # A VQFL codebook update is prepended (16-bit aligned) to the next
    # VQFR packet; odd sizes are rounded up.
    'wsvqa_vqfl': vqa([(FINF, b''),
                       (b'VQFL', payload(5, 8)),
                       (b'VQFR', payload(10, 9)),
                       (b'VQFR', payload(6, 10))]),
    # rate/channels/bps zero -> audio defaults 22050/mono/8.
    'wsvqa_defaults': vqa([(FINF, b''),
                           (b'SND0', payload(4, 11))],
                          rate=0, channels=0, bps=0),
    # Unknown header chunks are skipped; unknown data chunks too.
    'wsvqa_unknown': vqa([(b'VIEW', payload(6, 12)),
                          (b'ZBUF', payload(3, 13)),
                          (b'JUNK', payload(2, 14)),
                          (FINF, b''),
                          (b'CMDS', payload(5, 15)),
                          (b'VQFR', payload(8, 16))]),
    # fps outside 1..30 -> AVERROR_INVALIDDATA in read_header.
    'wsvqa_bad_fps': vqa([(FINF, b''),
                          (b'VQFR', payload(4, 17))], fps=0),
    'wsvqa_fps31': vqa([(FINF, b''),
                        (b'VQFR', payload(4, 18))], fps=31),
    # Truncated 42-byte header.
    'wsvqa_short': b'FORM' + struct.pack('>I', 40) + b'WVQA' + b'VQHD' +
                   struct.pack('>I', 42) + payload(20, 19),
}


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    for name, data in CASES.items():
        path = os.path.join(SCRATCH, name + '.vqa')
        with open(path, 'wb') as f:
            f.write(data)
        write_hex(os.path.join(HERE, name + '.vqa.hex'), data)
        reference(name, path)
        print(f'{name}: {len(data)} bytes')


if __name__ == '__main__':
    sys.exit(main())
