#!/usr/bin/env python3
"""Assemble the Wing Commander III movie fixtures used by
tests/oracle_wc3movie.rs.

Files are crafted from the chunk logic of libavformat/wc3movie.c
(FFmpeg 9.1):

    "FORM" u32be size "MOVE"
    header chunks until the first "BRCH":
      "BNAM" u32be size  name bytes          -> metadata title
      "SIZE" u32be 8     u32le width, height
      "PALT" u32be 768   768 palette bytes   -> appended to the video buffer
      "SOND"/"INDX" u32be size  skipped
      "_PC_" u32be size  12 bytes skipped
    "BRCH" u32be 0
    data chunks:
      "VGA " u32be size data   -> video packet (chunk header + data)
      "AUDI" u32be size data   -> audio packet, pts++
      "SHOT" u32be 4    4 bytes-> appended to the video buffer
      "TEXT" u32be size text   -> subtitle chunk, consumed

Run this from tests/wc3movie/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def chunk(tag, data, size=None):
    if size is None:
        size = len(data)
    return tag + struct.pack(">I", size) + data


def form(chunks):
    body = b"MOVE" + b"".join(chunks)
    return b"FORM" + struct.pack(">I", len(body)) + body


def header_chunks(name=b"WC3 Test", width=320, height=165, palette=None,
                  extra=()):
    out = []
    if name is not None:
        out.append(chunk(b"BNAM", name))
    if width is not None:
        out.append(chunk(b"SIZE", struct.pack("<II", width, height)))
    if palette is not None:
        out.append(chunk(b"PALT", palette))
    out.extend(extra)
    out.append(chunk(b"BRCH", b""))
    return out


def payload(n, seed):
    return bytes((seed + 11 * i) & 0xFF for i in range(n))


def subtitle(texts):
    out = b""
    for t in texts:
        out += bytes([len(t)]) + t + b"\0"
    return out


def craft(chunks):
    return form(header_chunks() + chunks)


FIXTURES = {
    # SHOT bytes are prepended to the following VGA packet and keep the
    # packet position of the first append.
    "wc3_basic": craft([
        chunk(b"SHOT", b"\x01\x02\x03\x04"),
        chunk(b"VGA ", payload(16, 0x20)),
        chunk(b"AUDI", payload(4, 0x40)),
        chunk(b"VGA ", payload(8, 0x60)),
        chunk(b"AUDI", payload(6, 0x80)),
    ]),
    # No SHOT: the VGA packet starts at its own chunk header.
    "wc3_vga_only": craft([
        chunk(b"VGA ", payload(10, 0x11)),
    ]),
    # Valid subtitle chunk between two audio packets.
    "wc3_text": craft([
        chunk(b"AUDI", payload(4, 0x22)),
        chunk(b"TEXT", subtitle([b"eng", b"ger", b"fra"])),
        chunk(b"AUDI", payload(4, 0x33)),
    ]),
    # SIZE overrides the default 320x165.
    "wc3_size": form(
        header_chunks(width=640, height=480) + [chunk(b"AUDI", payload(4, 1))]
    ),
    # PC__ skips 12 bytes no matter what the chunk size says.
    "wc3_pc_chunk": form(
        header_chunks(extra=[chunk(b"_PC_", bytes(12), size=999)]) +
        [chunk(b"AUDI", payload(4, 2))]
    ),
    # SOND/INDX are skipped using their size.
    "wc3_skip_chunks": form(
        header_chunks(extra=[chunk(b"SOND", bytes(7)), chunk(b"INDX", bytes(3))]) +
        [chunk(b"VGA ", payload(4, 3))]
    ),
    # No streams at all: BRCH immediately, then EOF.
    "wc3_empty": form(header_chunks()),
    # Header errors.
    "wc3_bad_probe": form([chunk(b"AUDI", payload(4, 4))]).replace(b"MOVE", b"MOVX", 1),
    "wc3_unknown_chunk": form(
        header_chunks(extra=[chunk(b"JUNK", bytes(4))])
    ),
    "wc3_bnam_short": form([
        b"BNAM" + struct.pack(">I", 32) + b"abc",  # claims 32, only 3 present
    ]),
    # Data errors.
    "wc3_bad_text": craft([
        chunk(b"TEXT", b"\x09eng\x00"),  # length byte walks past the chunk
    ]),
    "wc3_text_big": craft([
        chunk(b"TEXT", bytes(1100)),
        chunk(b"AUDI", payload(4, 5)),
    ]),
    "wc3_bad_data_chunk": craft([
        chunk(b"JUNK", bytes(4)),
    ]),
}


def capture(path, force):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if force:
        args += ["-f", "wc3movie"]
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


def main():
    forced = {"wc3_bad_probe"}
    for name, data in FIXTURES.items():
        force = name in forced
        path = HERE / f"{name}.mve"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.mve.hex").write_text(hextext + "\n")
        ref = capture(path, force)
        (HERE / f"{name}.mve.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.mve: {len(data)} bytes, force={force}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
