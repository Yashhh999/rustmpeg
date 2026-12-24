#!/usr/bin/env python3
"""Build the multiple-stsd fixtures from system FFmpeg 9.1 outputs.

Each output keeps the base file's mdat untouched but (1) duplicates the single
stsd entry (optionally replacing its 5-byte AAC AudioSpecificConfig with the
2-byte AAC-LC 44.1kHz mono ASC 0x12 0x08), (2) splits the single chunk into
two chunks of 5 samples and (3) adds a second stsc entry selecting the second
sample description. All moov box sizes are rebuilt bottom-up.
"""
import struct
import sys


def boxes(d, start, end):
    out = []
    p = start
    while p + 8 <= end:
        sz = int.from_bytes(d[p:p + 4], "big")
        typ = d[p + 4:p + 8]
        hdr = 8
        if sz == 1:
            sz = int.from_bytes(d[p + 8:p + 16], "big")
            hdr = 16
        elif sz == 0:
            sz = end - p
        out.append((typ, d[p:p + hdr], d[p + hdr:p + sz]))
        p += sz
    return out


def pack(typ, hdr, payload):
    if len(hdr) == 8:
        return struct.pack(">I", len(payload) + 8) + typ + payload
    return struct.pack(">I", 1) + typ + struct.pack(">Q", len(payload) + 16) + payload


def build(entries):
    return b"".join(pack(t, h, p) for t, h, p in entries)


def modify(data, path, fn):
    def rec(d, depth):
        es = boxes(d, 0, len(d))
        for i, (t, h, p) in enumerate(es):
            if t == path[depth]:
                if depth == len(path) - 1:
                    es[i] = (t, h, fn(p, h))
                else:
                    es[i] = (t, h, rec(p, depth + 1))
                break
        else:
            raise RuntimeError("missing box " + repr(path[depth]))
        return build(es)
    return rec(data, 0)


def payload(data, path):
    es = boxes(data, 0, len(data))
    for t, h, p in es:
        if t == path[0]:
            return p if len(path) == 1 else payload(p, path[1:])
    raise RuntimeError("missing box " + repr(path[0]))


STBL = [b"moov", b"trak", b"mdia", b"minf", b"stbl"]


def alter_aac_asc(entry):
    # esds DecSpecificInfo length 5 -> 2, ASC 12 08 56 e5 00 -> 12 08.
    old = b"\x05\x80\x80\x80\x05\x12\x08\x56\xe5\x00\x06\x80\x80\x80\x01\x02"
    new = b"\x05\x80\x80\x80\x02\x12\x08\x06\x80\x80\x80\x01\x02"
    assert old in entry
    e = entry.replace(old, new)
    j = e.find(b"esds")
    e = e[:j - 4] + (int.from_bytes(e[j - 4:j], "big") - 3).to_bytes(4, "big") + e[j:]
    e = (int.from_bytes(e[:4], "big") - 3).to_bytes(4, "big") + e[4:]
    e = e.replace(b"\x03\x80\x80\x80\x25", b"\x03\x80\x80\x80\x22", 1)
    e = e.replace(b"\x04\x80\x80\x80\x17", b"\x04\x80\x80\x80\x14", 1)
    return e


def build_variant(src, dst, alter_asc, first2):
    d = open(src, "rb").read()
    stsd = payload(d, STBL + [b"stsd"])
    assert int.from_bytes(stsd[4:8], "big") == 1
    entry0 = stsd[8:]
    entry1 = alter_aac_asc(entry0) if alter_asc else entry0
    new_stsd = struct.pack(">II", 0, 2) + entry0 + entry1
    stco = payload(d, STBL + [b"stco"])
    off = int.from_bytes(stco[8:12], "big")
    stsz = payload(d, STBL + [b"stsz"])
    entry_count = int.from_bytes(stsz[8:12], "big")
    assert entry_count == 10
    sizes = [int.from_bytes(stsz[12 + i * 4:16 + i * 4], "big") for i in range(entry_count)]
    new_stco = struct.pack(">IIII", 0, 2, off, off + sum(sizes[:5]))
    if first2:
        new_stsc = (struct.pack(">II", 0, 2)
                    + struct.pack(">III", 1, 5, 2)
                    + struct.pack(">III", 2, 5, 1))
    else:
        new_stsc = (struct.pack(">II", 0, 2)
                    + struct.pack(">III", 1, 5, 1)
                    + struct.pack(">III", 2, 5, 2))
    d = modify(d, STBL + [b"stsd"], lambda p, h: new_stsd)
    d = modify(d, STBL + [b"stco"], lambda p, h: new_stco)
    d = modify(d, STBL + [b"stsc"], lambda p, h: new_stsc)
    open(dst, "wb").write(d)
    print("wrote", dst, len(d))


if __name__ == "__main__":
    base_dir = sys.argv[1]
    build_variant(base_dir + "/base_aac.m4a", base_dir + "/multi_stsd.m4a", False, False)
    build_variant(base_dir + "/base_aac.m4a", base_dir + "/multi_stsd_alt.m4a", True, False)
    build_variant(base_dir + "/base_aac.m4a", base_dir + "/multi_stsd_first2.m4a", True, True)
    build_variant(base_dir + "/base_v.mp4", base_dir + "/multi_stsd_video.mp4", False, False)
