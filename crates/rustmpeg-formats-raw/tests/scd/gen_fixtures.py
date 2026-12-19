#!/usr/bin/env python3
"""Assemble the Square Enix SCD fixtures used by tests/oracle_scd.rs.

Files are crafted from the header logic of libavformat/scd.c (FFmpeg 9.1):

    [0..8)    "SEDBSSCF"
    [8..12)   version (3)
    [12..14)  unk1
    [14..16)  header_size
    [16..20)  file_size
    ...       header_size - 20 extra bytes
              then the 28-byte offset header:
              u16 count0, u16 count1, u16 count2, u16 unk2,
              u32 off0, u32 off1, u32 off2, u32 unk3, u32 unk4
    ...       table0 (count0 entries), table1 (tracks), table2
              each padded to a 512-entry boundary
    ...       track headers (32 bytes each) followed by their data

Demuxing is gated behind `-strict -2` upstream (experimental), so the
references are captured with it; scd_strict_default captures the refusal.

Run this from tests/scd/ with ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def be32(v):
    return struct.pack(">I", v & 0xFFFFFFFF)


def table(entries):
    raw = b"".join(be32(e) for e in entries)
    pad = (512 * ((len(entries) + 511) // 512) - len(entries)) * 4
    return raw + b"\0" * pad


def craft(tracks, version=3, header_size=None, extra_header=b"",
          magic=b"SEDBSSCF", count1=None, file_size=0):
    """tracks: dicts with channels/rate/data_type/data and optional
    loop_start/loop_end/data_offset/aux_count/length."""
    t1_off = 20 + len(extra_header) + 28
    # Table1 occupies a padded 512-entry block; the track bodies follow it.
    pos = t1_off + len(table([0] * len(tracks)))
    entries = []
    body = b""
    for t in tracks:
        data = t["data"]
        entries.append(pos)
        hdr = b"".join(be32(v) for v in [
            t.get("length", len(data)), t["channels"], t["rate"], t["data_type"],
            t.get("loop_start", 0), t.get("loop_end", 0), t.get("data_offset", 0),
            t.get("aux_count", 0)])
        body += hdr + data
        pos += 32 + len(data)
    t1 = table(entries)
    if header_size is None:
        header_size = 20 + len(extra_header)
    hdr = magic + be32(version) + struct.pack(">HH", 1024, header_size) + be32(file_size) + extra_header
    cnt1 = len(tracks) if count1 is None else count1
    oh = (struct.pack(">HHHH", 0, cnt1, 0, 0)
          + be32(0) + be32(t1_off) + be32(0) + be32(0) + be32(0))
    return hdr + oh + t1 + body


def track_pcm(data, channels=2, rate=44100, **kw):
    d = dict(channels=channels, rate=rate, data_type=0, data=data)
    d.update(kw)
    return d


def payload(n, seed):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


FIXTURES = {
    # Two interleaved PCM tracks, equal packet counts.
    "scd_two_pcm": craft([
        track_pcm(payload(16, 0x10), channels=2, rate=44100, loop_start=10, loop_end=20),
        track_pcm(payload(8, 0x40), channels=1, rate=8000, loop_start=1, loop_end=2),
    ]),
    "scd_one_pcm": craft([
        track_pcm(payload(12, 0x22), channels=6, rate=48000, loop_start=3, loop_end=9),
    ]),
    # Track 1 runs out first: current_track never advances past an exhausted
    # track, so the leftover track-0 packet is never returned.
    "scd_uneven": craft([
        track_pcm(payload(16, 0x33), channels=2, rate=44100),
        track_pcm(payload(4, 0x55), channels=1, rate=8000),
    ]),
    # No tracks at all: read_header returns 0 with zero streams.
    "scd_no_tracks": craft([]),
    # header_size larger than the minimum: the extra bytes are skipped.
    "scd_extra_header": craft(
        [track_pcm(payload(8, 0x66), channels=2, rate=22050)],
        extra_header=bytes(range(0x80, 0x8C)),
    ),
    # u32 loop values printed as unsigned decimals.
    "scd_max_loop": craft([
        track_pcm(payload(8, 0x77), channels=2, rate=16000,
                  loop_start=0xFFFFFFFF, loop_end=0xFFFFFFFF),
    ]),
    # Read errors.
    "scd_short_header": b"SEDB",
    "scd_bad_magic": craft([track_pcm(payload(4, 1))], magic=b"SEDBSSDF"),
    "scd_bad_version": craft([track_pcm(payload(4, 1))], version=4),
    "scd_bad_header_size": craft([track_pcm(payload(4, 1))], header_size=19),
    "scd_bad_channels": craft([
        dict(channels=0, rate=8000, data_type=0, data=b""),
    ]),
    "scd_bad_channels_hi": craft([
        dict(channels=9, rate=8000, data_type=0, data=b""),
    ]),
    "scd_bad_rate": craft([
        dict(channels=1, rate=192000, data_type=0, data=b""),
    ]),
    "scd_bad_loop": craft([
        track_pcm(payload(4, 1), loop_start=5, loop_end=4),
    ]),
    # Refusal without -strict -2 (same bytes as scd_two_pcm).
    "scd_strict_default": craft([
        track_pcm(payload(16, 0x10), channels=2, rate=44100, loop_start=10, loop_end=20),
        track_pcm(payload(8, 0x40), channels=1, rate=8000, loop_start=1, loop_end=2),
    ]),
}


def capture(path, force, strict):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_data_hash", "md5"]
    if strict:
        args += ["-strict", "-2"]
    if force:
        args += ["-f", "scd"]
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
    forced = {
        "scd_short_header", "scd_bad_magic",
    }
    relaxed = {
        "scd_two_pcm", "scd_one_pcm", "scd_uneven", "scd_no_tracks",
        "scd_extra_header", "scd_max_loop", "scd_bad_magic",
        "scd_bad_version", "scd_bad_header_size", "scd_bad_channels",
        "scd_bad_channels_hi", "scd_bad_rate", "scd_bad_loop",
    }
    for name, data in FIXTURES.items():
        force = name in forced
        strict = name in relaxed
        path = HERE / f"{name}.scd"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.scd.hex").write_text(hextext + "\n")
        ref = capture(path, force, strict)
        (HERE / f"{name}.scd.ffprobe.txt").write_text(ref, newline="\n")
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.scd: {len(data)} bytes, force={force}, strict={strict}, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
