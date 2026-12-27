#!/usr/bin/env python3
"""Generate RealMedia fixtures + ffprobe 9.1 references.

The valid containers are produced with the system ffmpeg 9.1 RM muxer
(`ff_rm_muxer`, libavformat/rmenc.c) from lavfi sources, so they are genuine
RealMedia files:

    ffmpeg -f lavfi -i sine=...  -c:a ac3  -f rm out.rm
    ffmpeg -f lavfi -i testsrc=... -c:v rv10 -f rm out.rm
    ffmpeg -f lavfi -i testsrc=... -c:v rv20 -f rm out.rm
    ffmpeg -f lavfi -i sine=... -f lavfi -i testsrc=... -c:a ac3 -c:v rv20 -f rm out.rm

For each valid fixture the reference is:
    <name>.rm.hex          the fixture bytes
    <name>.rm.ffprobe.txt  ffprobe -show_format -show_streams -show_packets
                           -show_data_hash md5 output (+ [rc=N]/[stderr])
    <name>.remux.rm.hex    ffmpeg -i in.rm -c copy -fflags +bitexact
                           -flags +bitexact -map_metadata -1 -f rm out.rm

The remux reference is what the Rust demuxer+muxer must reproduce. Note the
RM video round-trip is not a fixed point: the demuxer re-assembles slices
into frames with a 9-byte RealVideo prefix (rm_assemble_video_frame), so the
remux differs from the original by 9 bytes per video packet. Comparing
against the ffmpeg remux (not the original) is the correct oracle.

The edge cases are crafted from the rm_read_header / rm_sync logic:
    rm_empty      0 bytes
    rm_bad_magic  wrong magic
    rm_short      ".RMF" only (truncated header)
    rm_trunc_pkt  valid header, packet payload cut short
    rm_ra_old     very old .ra format (rm_read_header_old)

Run this from tests/rm/ with ffmpeg/ffprobe 9.1 on PATH:

    python gen_fixtures.py
"""
import os
import struct
import subprocess
import sys

OUT = os.path.dirname(os.path.abspath(__file__))


def run(cmd, **kw):
    return subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, **kw)


def hexdump(data):
    return "\n".join(
        " ".join("%02x" % b for b in data[i:i + 32]) for i in range(0, len(data), 32)
    ) + "\n"


def ffprobe_ref(name):
    r = run(["ffprobe", "-v", "error", "-show_format", "-show_streams",
             "-show_packets", "-show_data_hash", "md5", name + ".rm"])
    ref = r.stdout + "[rc=%d]\n[stderr]\n" % r.returncode + r.stderr
    with open(os.path.join(OUT, name + ".rm.ffprobe.txt"), "w", newline="\n") as f:
        f.write(ref)
    return r.returncode


def remux_ref(name):
    src = name + ".rm"
    dst = name + ".remux.rm"
    r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", src,
             "-c", "copy", "-fflags", "+bitexact", "-flags", "+bitexact",
             "-map_metadata", "-1", "-f", "rm", "-y", dst])
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        return False
    data = open(os.path.join(OUT, dst), "rb").read()
    with open(os.path.join(OUT, name + ".remux.rm.hex"), "w") as f:
        f.write(hexdump(data))
    os.unlink(os.path.join(OUT, dst))
    return True


def gen_ffmpeg(name, inputs, codecs, extra):
    """inputs: list of lavfi arg lists; codecs: list of -c args."""
    src = name + ".rm"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    for inp in inputs:
        cmd += ["-f", "lavfi", "-i", inp]
    cmd += codecs + extra + ["-f", "rm", "-y", src]
    r = run(cmd)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        return False
    data = open(os.path.join(OUT, src), "rb").read()
    with open(os.path.join(OUT, name + ".rm.hex"), "w") as f:
        f.write(hexdump(data))
    ffprobe_ref(name)
    ok = remux_ref(name)
    os.unlink(os.path.join(OUT, src))
    return ok


def craft(name, data):
    with open(os.path.join(OUT, name + ".rm"), "wb") as f:
        f.write(data)
    rc = ffprobe_ref(name)
    with open(os.path.join(OUT, name + ".rm.hex"), "w") as f:
        f.write(hexdump(data))
    os.unlink(os.path.join(OUT, name + ".rm"))
    return rc


def main():
    ok = True
    # --- genuine ffmpeg-muxed containers ---
    ok &= gen_ffmpeg("rm_ac3",
                     ["sine=frequency=440:sample_rate=44100:duration=1"],
                     ["-c:a", "ac3", "-b:a", "192k"], [])
    ok &= gen_ffmpeg("rm_rv10",
                     ["testsrc=size=160x128:rate=25:duration=1"],
                     ["-c:v", "rv10"], [])
    ok &= gen_ffmpeg("rm_rv20",
                     ["testsrc=size=160x128:rate=25:duration=1"],
                     ["-c:v", "rv20"], [])
    ok &= gen_ffmpeg("rm_av",
                     ["sine=frequency=440:sample_rate=44100:duration=1",
                      "testsrc=size=160x128:rate=25:duration=1"],
                     ["-c:a", "ac3", "-b:a", "192k", "-c:v", "rv20"], [])

    # --- crafted edge cases ---
    ok &= craft("rm_empty", b"") == 1
    ok &= craft("rm_bad_magic", b"not an rm file" + bytes(64)) == 1
    ok &= craft("rm_short", b".RMF") == 1
    # valid .RMF/.PROP/.DATA header, then a packet whose declared size is
    # larger than the remaining bytes -> short read (CORRUPT).
    hdr = bytearray()
    hdr += b".RMF" + struct.pack(">I", 18) + struct.pack(">H", 0) + struct.pack(">I", 0) + struct.pack(">I", 5)
    # PROP
    prop = struct.pack(">IIIIIIII", 192000, 192000, 1024, 1024, 1, 1000, 0, 0)
    prop += struct.pack(">I", 0)  # data offset (patched below)
    prop += struct.pack(">H", 1) + struct.pack(">H", 3)
    prop_body = struct.pack(">H", 0) + prop
    hdr += b"PROP" + struct.pack(">I", 10 + len(prop_body)) + prop_body
    # DATA: size, ver, nb_packets, next
    data_off = len(hdr) + 18
    hdr[60:64] = struct.pack(">I", data_off)  # patch PROP data offset
    pkt = struct.pack(">I", 100 + 12) + struct.pack(">H", 0) + struct.pack(">I", 0) + b"\x00\x02"
    pkt += bytes(range(100))  # only 100 of the declared 100 payload bytes
    hdr += b"DATA" + struct.pack(">I", 10 + 8 + len(pkt)) + struct.pack(">H", 0) + struct.pack(">I", 1) + struct.pack(">I", 0)
    hdr += pkt
    ok &= craft("rm_trunc_pkt", bytes(hdr)) == 0

    # very old .ra format: ".ra\xfd" + u16 version(3) + u16 header_size + ...
    ra = bytearray()
    ra += b".ra\xfd"
    ra += struct.pack(">H", 3)  # version 3
    ra += struct.pack(">H", 0)  # header_size (0 -> no fourcc)
    ra += bytes(8)  # skip 8
    ra += struct.pack(">H", 0)  # bytes_per_minute
    ra += bytes(4)  # skip 4
    # rm_read_metadata(wide=0): four u8-length strings
    for _ in range(4):
        ra += b"\x00"
    ok &= craft("rm_ra_old", bytes(ra)) == 0

    print("done ok=%s" % ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
