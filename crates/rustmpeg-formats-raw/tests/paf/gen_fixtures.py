#!/usr/bin/env python3
"""Assemble the Packed Animation File fixtures used by tests/oracle_paf.rs.

Files are crafted from the header logic of libavformat/paf.c (FFmpeg 9.1):

    [0..132)   "Packed Animation File V1.0\\n(c) 1992-96 Amazing Studio\\x0a\\x1a"
    [132..)    u32le nb_frames, u32le frame_ms, u32le width, u32le height,
               u32le skip, u32le buffer_size, u32le preload_count,
               u32le frame_blks, u32le start_offset, u32le max_video_blks,
               u32le max_audio_blks
    ...        seek to buffer_size; three tables padded to 512 entries:
               blocks_count_table[nb_frames], frames_offset_table[nb_frames],
               blocks_offset_table[frame_blks] (bit 31 = audio block)
    ...        seek to start_offset; blocks of buffer_size bytes

Run this from tests/paf/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

MAGIC = (b"Packed Animation File V1.0\n(c) 1992-96 Amazing Studio\x0a\x1a")


def le32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def table(entries):
    raw = b"".join(le32(e) for e in entries)
    pad = (512 * ((len(entries) + 511) // 512) - len(entries)) * 4
    return raw + b"\0" * pad


def craft(buffer_size=214, max_video=1, max_audio=23, frame_blks=2,
          nb_frames=2, preload=2, frame_ms=20, width=320, height=200,
          blocks_count=None, frame_offsets=None, block_offsets=None,
          block_data=None, magic=MAGIC, start_offset=None, tail=None):
    if blocks_count is None:
        blocks_count = [0] * nb_frames
    if frame_offsets is None:
        frame_offsets = [32, 0][:nb_frames]
    if block_offsets is None:
        block_offsets = [0, 0x80000000 | 4494]
    if start_offset is None:
        start_offset = buffer_size + sum(len(table(t)) for t in
                                         (blocks_count, frame_offsets, block_offsets))
    # read_header skips 132 bytes, so the fields start there even though the
    # magic itself is shorter.
    hdr = magic.ljust(132, b"\0")
    hdr += le32(nb_frames) + le32(frame_ms) + le32(width) + le32(height)
    hdr += le32(0)
    hdr += (le32(buffer_size) + le32(preload) + le32(frame_blks)
            + le32(start_offset) + le32(max_video) + le32(max_audio))
    hdr = hdr.ljust(buffer_size, b"\0")
    body = table(blocks_count) + table(frame_offsets) + table(block_offsets)
    if block_data is None:
        block_data = bytes((i * 3 + 1) & 0xFF for i in range(buffer_size * len(block_offsets)))
    data = hdr + body + block_data
    if tail:
        data += tail
    return data


def main():
    # Block 0 fills video[0..214]; block 1 fills audio[4494..4708] (the
    # second-to-last block), which latches the audio packet. The first video
    # byte at frame offset 32 has bit 0x20 set -> KEY.
    base = craft()
    first_video = 214 + 3 * 2048  # start_offset
    base = bytearray(base)
    base[first_video + 32] = 0x20
    basic = bytes(base)

    # Same geometry but the first video byte lacks 0x20: no KEY flag.
    nokey = bytearray(craft(frame_offsets=[32, 0]))
    nokey[first_video + 32] = 0x10
    nokey[first_video] = 0x00  # second frame starts at offset 0

    FIXTURES = {
        "paf_basic": basic,
        "paf_no_key": bytes(nokey),
        # frame_ms is reduced by avpriv_set_pts_info: 40/1000 -> 1/25.
        "paf_framems": craft(frame_ms=40),
        # The magic is only checked by the probe: forcing demuxes anyway.
        "paf_bad_magic": craft(magic=b"X" + MAGIC[1:]),
        # Header read errors.
        "paf_short": MAGIC + le32(2),
        "paf_bad_frame_ms": craft(frame_ms=0),
        "paf_bad_buffer": craft(buffer_size=174),
        "paf_big_buffer": craft(buffer_size=2049),
        "paf_bad_audio": craft(max_audio=1),
        "paf_bad_video": craft(max_video=0),
        "paf_bad_frame_blks": craft(frame_blks=0),
        "paf_bad_frames": craft(nb_frames=0),
        "paf_bad_preload": craft(preload=0),
        # Tables truncated before their entries are complete.
        "paf_trunc_table": craft()[:214 + 4],
        # Packet errors.
        "paf_frame_off_over": craft(frame_offsets=[300, 0]),
        "paf_audio_off_over": craft(block_offsets=[0, 0x80000000 | 4709]),
        "paf_video_off_over": craft(block_offsets=[200, 0x80000000 | 4494]),
        "paf_block_over": craft(preload=3, frame_blks=2),
        # Extra data after the last frame is never read.
        "paf_tail": craft(tail=b"TRAILING"),
    }

    forced = {"paf_bad_magic"}
    for name, data in FIXTURES.items():
        force = name in forced
        path = HERE / f"{name}.paf"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.paf.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.paf.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.paf: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "paf"]
    args.append(path.name)
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    out = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")

    packets, streams, formats = [], [], []
    cur = None
    pkt = []
    for line in out.splitlines():
        if line == "[STREAM]":
            cur = []
            streams.append(cur)
        elif line == "[/STREAM]":
            cur = None
        elif line == "[FORMAT]":
            cur = []
            formats.append(cur)
        elif line == "[/FORMAT]":
            cur = None
        elif line == "[PACKET]":
            pkt = []
        elif line == "[/PACKET]":
            packets.append(pkt)
            pkt = []
        elif cur is not None:
            cur.append(line)
        elif pkt or line.strip():
            pkt.append(line)
    text = ""
    for p in packets:
        text += "[PACKET]\n" + "\n".join(p) + "\n[/PACKET]\n"
    for s in streams:
        text += "[STREAM]\n" + "\n".join(s) + "\n[/STREAM]\n"
    for f in formats:
        text += "[FORMAT]\n" + "\n".join(f) + "\n[/FORMAT]\n"
    text += "[stderr]\n" + err
    return text + f"[rc={r.returncode}]\n"


if __name__ == "__main__":
    sys.exit(main())
