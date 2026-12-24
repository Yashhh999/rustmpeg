"""Inject an `sbgp` (grouping_type `rap `) box into every `stbl` of a MOV/MP4.

Usage: python inject_sbgp.py input.mp4 output.mp4

FFmpeg's mov muxer never writes RAP groups, so the fixture is an FFmpeg 9.1
output with this extra box. Parent box sizes are updated; the fixture keeps
`moov` after `mdat`, so chunk offsets stay valid.
"""
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()


def make_sbgp(entries):
    payload = struct.pack(">I4s", 0, b"rap ") + struct.pack(">I", len(entries))
    for count, index in entries:
        payload += struct.pack(">II", count, index)
    return struct.pack(">I4s", 8 + len(payload), b"sbgp") + payload


sbgp = make_sbgp([(3, 1), (2, 0), (3, 1), (2, 0)])


def rebuild(start, end):
    p = start
    out = b""
    while p + 8 <= end:
        sz, typ = struct.unpack(">I4s", data[p : p + 8])
        hdr = 8
        if sz == 1:
            sz = struct.unpack(">Q", data[p + 8 : p + 16])[0]
            hdr = 16
        elif sz == 0:
            sz = end - p
        if sz < hdr or p + sz > end:
            out += data[p:end]
            break
        t = typ.decode("latin1")
        if t in ("moov", "trak", "mdia", "minf", "stbl"):
            newpayload = rebuild(p + hdr, p + sz)
            if t == "stbl":
                newpayload += sbgp
            newsz = hdr + len(newpayload)
            if hdr == 16:
                out += struct.pack(">I4sQ", 1, typ, newsz) + newpayload
            else:
                out += struct.pack(">I4s", newsz, typ) + newpayload
        else:
            out += data[p : p + sz]
        p += sz
    return out


open(dst, "wb").write(rebuild(0, len(data)))
