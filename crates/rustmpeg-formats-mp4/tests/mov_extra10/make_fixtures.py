#!/usr/bin/env python3
"""Build the tests/mov_extra10 fixtures from system FFmpeg 9.1 outputs.

Run from the tests/mov_extra10 directory:

    python make_fixtures.py

`hevc_base.mp4` is a real FFmpeg 9.1/libx265 output. `multi_tag.mp4` and
`dup_stsd.m4a` start from the real FFmpeg 9.1 outputs in ../mov_extra9. The
`hevc_open_gop.mp4` / `hevc_sync_idr.mp4` files add `sgpd`/`sbgp` `sync` boxes
to `hevc_base.mp4`'s `stbl` (FFmpeg's mov muxer never writes them).
"""
import struct
import subprocess

PACK_CONTAINERS = (b"moov", b"trak", b"mdia", b"minf", b"stbl")


def boxes(data, start=0, end=None):
    if end is None:
        end = len(data)
    out = []
    p = start
    while p + 8 <= end:
        sz, typ = struct.unpack(">I4s", data[p:p + 8])
        hdr = 8
        if sz == 1:
            sz = struct.unpack(">Q", data[p + 8:p + 16])[0]
            hdr = 16
        elif sz == 0:
            sz = end - p
        if sz < hdr or p + sz > end:
            break
        out.append((typ, data[p + hdr:p + sz], hdr))
        p += sz
    return out


def pack(typ, payload, hdr=8):
    if hdr == 16:
        return struct.pack(">I4sQ", 1, typ, 16 + len(payload)) + payload
    return struct.pack(">I4s", 8 + len(payload), typ) + payload


def make_sgpd_sync(nal_type):
    # version 1, flags 0, grouping_type 'sync', default_length 1, entry_count 1
    payload = struct.pack(">I4sII", 1 << 24, b"sync", 1, 1) + bytes([nal_type & 0x3f])
    return pack(b"sgpd", payload)


def make_sbgp_sync(entries, version=0, param=0):
    payload = struct.pack(">I4s", version << 24, b"sync")
    if version == 1:
        payload += struct.pack(">I", param)
    payload += struct.pack(">I", len(entries))
    for count, index in entries:
        payload += struct.pack(">II", count, index)
    return pack(b"sbgp", payload)


def rebuild_stbl_children(stbl_payload, stsd_transform=None, append=b""):
    out = b""
    for typ, payload, hdr in boxes(stbl_payload):
        if typ == b"stsd" and stsd_transform is not None:
            payload = stsd_transform(payload)
        out += pack(typ, payload, hdr)
    return out + append


def rewrite_tree(data, stsd_transform=None, append=b"", only_first_stbl=True):
    """Rebuild every container, modifying the first stbl (if any)."""
    state = {"done": False}

    def rec(chunk):
        out = b""
        for typ, payload, hdr in boxes(chunk):
            if typ in PACK_CONTAINERS:
                if typ == b"stbl" and (not only_first_stbl or not state["done"]):
                    state["done"] = True
                    new_payload = rebuild_stbl_children(
                        payload, stsd_transform, append
                    )
                else:
                    new_payload = rec(payload)
                out += pack(typ, new_payload, hdr)
            else:
                out += pack(typ, payload, hdr)
        return out

    return rec(data)


def split_stsd(payload):
    version_flags, entries = struct.unpack(">II", payload[:8])
    assert entries == 1
    pos = 8
    entry_size = struct.unpack(">I", payload[pos:pos + 4])[0]
    entry = payload[pos:pos + entry_size]
    assert pos + entry_size == len(payload)
    return version_flags, entry


def duplicate_stsd_with_tag(tag):
    def transform(payload):
        version_flags, entry = split_stsd(payload)
        entry2 = bytearray(entry)
        entry2[4:8] = tag
        new_payload = struct.pack(">II", version_flags, 2) + entry + bytes(entry2)
        return new_payload

    return transform


# CRA keyframe pattern of hevc_base.mp4: sample 0 is an IDR, samples
# 3, 8, 13, 18, 23 are CRA (NAL unit type 21).
CRA_SAMPLE_IDS = (3, 8, 13, 18, 23)


def build_sbgp_entries(total=30):
    entries = []
    prev = 0
    for s in CRA_SAMPLE_IDS:
        if s > prev:
            entries.append((s - prev, 0))
        entries.append((1, 1))
        prev = s + 1
    if total > prev:
        entries.append((total - prev, 0))
    return entries


def main():
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=1.2",
        "-c:v", "libx265", "-pix_fmt", "yuv420p",
        "-x265-params", "keyint=5:min-keyint=5:open-gop=1:bframes=2:scenecut=0",
        "-tag:v", "hvc1", "-fflags", "+bitexact", "hevc_base.mp4",
    ])

    base_hevc = open("hevc_base.mp4", "rb").read()
    entries = build_sbgp_entries()
    open("hevc_open_gop.mp4", "wb").write(rewrite_tree(
        base_hevc, append=make_sgpd_sync(21) + make_sbgp_sync(entries)))
    open("hevc_sync_idr.mp4", "wb").write(rewrite_tree(
        base_hevc, append=make_sgpd_sync(19) + make_sbgp_sync(entries)))

    base_v = open("../mov_extra9/base_v.mp4", "rb").read()
    open("multi_tag.mp4", "wb").write(
        rewrite_tree(base_v, stsd_transform=duplicate_stsd_with_tag(b"hev1")))

    base_aac = open("../mov_extra9/base_aac.m4a", "rb").read()

    # Insert a second copy of the stsd box right after the first one.
    def add_dup_stsd(chunk):
        out = b""
        for typ, payload, hdr in boxes(chunk):
            if typ in PACK_CONTAINERS:
                if typ == b"stbl":
                    new_payload = b""
                    for t2, p2, h2 in boxes(payload):
                        new_payload += pack(t2, p2, h2)
                        if t2 == b"stsd":
                            new_payload += pack(t2, p2, h2)
                    out += pack(typ, new_payload, hdr)
                else:
                    out += pack(typ, add_dup_stsd(payload), hdr)
            else:
                out += pack(typ, payload, hdr)
        return out

    open("dup_stsd.m4a", "wb").write(add_dup_stsd(base_aac))
    print("wrote hevc_base.mp4, hevc_open_gop.mp4, hevc_sync_idr.mp4, multi_tag.mp4, dup_stsd.m4a")


if __name__ == "__main__":
    main()
