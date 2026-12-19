#!/usr/bin/env python3
"""Craft the argo_cvg fixtures + ffprobe references used by
tests/oracle_argo_cvg_wsvqa_vmd.rs.

libavformat/argo_cvg.c has both a demuxer and a muxer in FFmpeg 9.1. The
inputs are built from the C header logic (12-byte little-endian header,
16-byte blocks of 28 samples, trailing checksum) and the references are
real ffprobe 9.1 output captured with:

    ffprobe -hide_banner -f argo_cvg -show_format -show_streams \
            -show_packets <file>.cvg

The mux expectations are produced by remuxing the crafted inputs with the
system ffmpeg 9.1 argo_cvg muxer (`-c copy`), which must be byte-identical
to ArgoCvgMuxer's output.

Run from the crate root:  python tests/argo_cvg/gen_fixtures.py
"""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.join(os.environ.get('TEMP', '/tmp'), 'opencode', 'w228_fmt', 'argo_cvg')
FFPROBE = 'ffprobe'
FFMPEG = 'ffmpeg'


def payload(n, seed=0):
    return bytes(((seed + i) * 37 + 11) & 0xFF for i in range(n))


def cvg(payload, loop=0, reverb=1, size=None, checksum=None):
    if size is None:
        size = 8 + len(payload)
    if checksum is None:
        checksum = loop + reverb + sum(payload)
        checksum += (size & 255) + ((size >> 8) & 255) + ((size >> 16) & 255) + (size >> 24)
        checksum &= 0xFFFFFFFF
    return struct.pack('<III', size, loop, reverb) + payload + struct.pack('<I', checksum)


def write_hex(path, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    with open(path, 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


def reference(name, filename, fmt):
    r = subprocess.run(
        [FFPROBE, '-hide_banner', '-f', fmt, '-show_format', '-show_streams',
         '-show_packets', filename],
        capture_output=True)
    with open(os.path.join(HERE, name + '.cvg.ffprobe.txt'), 'w', newline='\n') as f:
        f.write(r.stdout.decode(errors='replace'))
        f.write(f'[rc={r.returncode}]\n')
        f.write('[stderr]\n')
        f.write(r.stderr.decode(errors='replace'))


CASES = {
    'cvg_basic': cvg(payload(3 * 512 + 16, 1)),
    'cvg_loop': cvg(payload(32, 2), loop=1, reverb=0),
    'cvg_short_payload': cvg(payload(20, 5)),
    # size says 2 blocks: the first read consumes both, then EOF - the 8
    # trailing payload bytes before the checksum are never read.
    'cvg_blocks_eof': cvg(payload(40, 6), size=8 + 32),
    'cvg_bad_size': cvg(payload(16, 3), size=7),
    'cvg_truncated': cvg(payload(32, 4), size=8 + 64),
    # One of the "special" retail files: the override table matches on
    # basename + header + checksum and changes the sample rate to 88200.
    'cvg_override': cvg(payload(23584, 8), loop=0, reverb=1,
                        checksum=2495499),
}

# (mux case name, source fixture, muxer options, expected file name)
MUX_CASES = [
    ('cvg_basic', 'cvg_basic', [], 'cvg_basic.mux.cvg'),
    ('cvg_loop', 'cvg_loop', ['-loop', '1', '-reverb', '0'], 'cvg_loop.mux.cvg'),
]


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    for name, data in CASES.items():
        path = os.path.join(SCRATCH, name + '.cvg')
        with open(path, 'wb') as f:
            f.write(data)
        write_hex(os.path.join(HERE, name + '.cvg.hex'), data)
        if name == 'cvg_override':
            os.replace(path, os.path.join(SCRATCH, 'CRYS.CVG'))
            path = os.path.join(SCRATCH, 'CRYS.CVG')
        reference(name, path, 'argo_cvg')
        print(f'{name}: {len(data)} bytes')

    for name, src, opts, out_name in MUX_CASES:
        src_path = os.path.join(SCRATCH, src + '.cvg')
        out_path = os.path.join(SCRATCH, out_name)
        subprocess.run([FFMPEG, '-v', 'error', '-f', 'argo_cvg', '-i', src_path,
                        '-c', 'copy'] + opts + ['-f', 'argo_cvg', '-y', out_path],
                       check=True)
        with open(out_path, 'rb') as f:
            data = f.read()
        write_hex(os.path.join(HERE, out_name + '.hex'), data)
        print(f'{out_name}: {len(data)} bytes')


if __name__ == '__main__':
    sys.exit(main())
