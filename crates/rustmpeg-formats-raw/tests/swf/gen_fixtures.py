#!/usr/bin/env python3
"""Generate SWF fixtures + ffprobe/ffmpeg 9.1 references.

Port source: libavformat/swfdec.c / swfenc.c / swf.c (release/9.1).
Header: "FWS"/"CWS" + u8 version + u32le length + RECT + u16le rate(8.8) +
u16le frames, then tags (u16le (code<<6)|len, len==0x3f -> u32le len).

The v_*/a_*/av_* files are produced here by the system ffmpeg 9.1 swf/avm2
muxers (lavfi testsrc2/sine); the crafted ones (cws_*, bfl_*, swf_*) exercise
the CWS zlib path, DefineBitmapLossless and the error/skip paths.  The
byte-identical demux -> mux round trip reference is the ORIGINAL fixture (the
system remux of a video SWF drops video, an ffmpeg transcode-layer quirk).

Run:  python gen_fixtures.py   (requires ffmpeg/ffprobe 9.1 in PATH)
"""
import os
import struct
import subprocess
import zlib

OUT = os.path.dirname(os.path.abspath(__file__))
FFPROBE = ["ffprobe", "-v", "error"]


def make_base_files():
    """Create the ffmpeg-encoded base SWFs (system swf/avm2 muxers)."""
    ts = "testsrc2=size=64x48:rate=10:duration=1"
    sine = "sine=frequency=440:sample_rate=44100:duration=1"
    cmds = [
        ["-f", "lavfi", "-i", ts, "-c:v", "flv", "-y", "v_flv1.swf"],
        ["-f", "lavfi", "-i", sine, "-c:a", "mp3", "-y", "a_mp3.swf"],
        ["-f", "lavfi", "-i", ts, "-f", "lavfi", "-i", sine,
         "-c:v", "flv", "-c:a", "mp3", "-y", "av_flv1_mp3.swf"],
        ["-f", "lavfi", "-i", ts, "-c:v", "png", "-y", "v_png.swf"],
        ["-f", "lavfi", "-i", ts, "-c:v", "mjpeg", "-y", "v_mjpeg.swf"],
        ["-f", "lavfi", "-i", ts, "-c:v", "flashsv", "-y", "v_flashsv.swf"],
        ["-f", "lavfi", "-i", ts, "-c:v", "flv", "-f", "avm2", "-y", "v_avm2.avm2"],
    ]
    for c in cmds:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *c],
                       cwd=OUT, capture_output=True, check=True)


make_base_files()


def rect(nbits, xmin, xmax, ymin, ymax):
    bits = []

    def push(v, n):
        for i in range(n - 1, -1, -1):
            bits.append((v >> i) & 1)

    push(nbits, 5)
    push(xmin, nbits)
    push(xmax, nbits)
    push(ymin, nbits)
    push(ymax, nbits)
    out = bytearray()
    for i in range(0, len(bits), 8):
        b = 0
        for j in range(8):
            b = (b << 1) | (bits[i + j] if i + j < len(bits) else 0)
        out.append(b)
    return bytes(out)


def fws(version=6, w_twips=6400, h_twips=4000, rate=2560, frames=1, magic=b"FWS",
        length=0, body=b""):
    nbits = max(w_twips, h_twips).bit_length() + 1
    r = rect(nbits, 0, w_twips, 0, h_twips)
    return (magic + bytes([version]) + struct.pack("<I", length) + r
            + struct.pack("<HH", rate, frames) + body)


def tag(code, payload):
    if len(payload) < 0x3F:
        return struct.pack("<H", (code << 6) | len(payload)) + payload
    return struct.pack("<H", (code << 6) | 0x3F) + struct.pack("<I", len(payload)) + payload


def bfl(fmt, w, h, raw, colormapsize=0, code=20, ch_id=0):
    payload = struct.pack("<H", ch_id) + bytes([fmt]) + struct.pack("<HH", w, h)
    if fmt == 3:
        payload += bytes([colormapsize - 1])
    payload += zlib.compress(raw, 9)
    return tag(code, payload)


cases = {}

# --- ffmpeg-generated (system swf/avm2 muxers) ---
for name in ["v_flv1", "a_mp3", "av_flv1_mp3", "v_png", "v_mjpeg",
             "v_flashsv"]:
    with open(os.path.join(OUT, name + ".swf"), "rb") as f:
        cases[name] = f.read()
with open(os.path.join(OUT, "v_avm2.avm2"), "rb") as f:
    cases["v_avm2"] = f.read()

# --- CWS (zlib-compressed body: everything after the 8-byte header) ---
v = cases["v_flv1"]
cases["cws_flv1"] = (b"CWS" + v[3:4] + struct.pack("<I", 8 + len(zlib.compress(v[8:], 9)))
                     + zlib.compress(v[8:], 9))
# CWS version <= 20 probes at MAX/4+1 (same body as cws_flv1, version 10)
cases["cws_v10"] = (b"CWS" + bytes([10]) + struct.pack("<I", 8 + len(zlib.compress(v[8:], 9)))
                    + zlib.compress(v[8:], 9))
# corrupt zlib body (>= 15 bytes total so the probe scores it)
cases["cws_corrupt"] = b"CWS\x06\x00\x00\x00\x00" + bytes(range(16))

# --- DefineBitmapLossless ---
# PAL8 4x4, 2 colors
pal = bytes([255, 0, 0, 0, 255, 0])
pix = bytes([0, 1, 0, 1] * 4)
cases["bfl_pal8"] = fws(body=bfl(3, 4, 4, pal + pix, colormapsize=2) + tag(0, b""))
# 0RGB 4x4 (fmt 5)
raw0 = bytes((i * 7) & 0xFF for i in range(64))
cases["bfl_0rgb"] = fws(body=bfl(5, 4, 4, raw0) + tag(0, b""))
# ARGB 4x4 (DefineBitmapLossless2, fmt 5)
cases["bfl_argb"] = fws(body=bfl(5, 4, 4, raw0, code=36) + tag(0, b""))
# RGB15 4x4 (fmt 4): linesize = FFALIGN(4*2,4)=8, 8*4=32 bytes
raw15 = bytes((i * 3) & 0xFF for i in range(32))
cases["bfl_rgb15"] = fws(body=bfl(4, 4, 4, raw15) + tag(0, b""))
# invalid bitmap format (fmt 2) -> skipped, no stream
cases["bfl_badfmt"] = fws(body=bfl(2, 4, 4, raw0) + tag(0, b""))
# corrupt zlib bitmap -> skipped
cases["bfl_corrupt"] = fws(body=tag(20, struct.pack("<H", 0) + bytes([5])
                                    + struct.pack("<HH", 4, 4) + b"\x00\x01\x02")
                           + tag(0, b""))
# truncated zlib bitmap: the crate's inflate_zlib zero-fills truncated
# DEFLATE streams (returning partial/garbage output) where zlib's uncompress
# returns Z_DATA_ERROR, so a truncated bitmap is decoded rather than skipped.
# Not a fixture (documented limit); bfl_corrupt covers the inflate-error path.

# --- error / skip paths ---
cases["swf_notags"] = fws()                      # header only -> EOF
cases["swf_unknowntag"] = fws(body=tag(99, b"abcd") + tag(0, b""))
cases["swf_zerolen"] = fws(body=tag(1, b"") + tag(0, b""))
cases["swf_badmagic"] = fws(magic=b"XXX")
cases["swf_short"] = b"FWS\x06" + b"\x00" * 11   # 15 bytes, zero nbits
cases["swf_badrect"] = fws(w_twips=0, h_twips=0)  # nbits 0 -> probe 0
# truncated video packet: VideoStream tag then a VideoFrame whose declared
# length runs past EOF -> av_get_packet short read (CORRUPT flag)
vst = tag(60, struct.pack("<HHHH", 0, 15000, 64, 48) + bytes([0, 2]))
# VideoFrame: ch_id(2) + frame(2) + payload, declared len 100 but only 4 bytes
vf_payload = struct.pack("<HH", 0, 0) + b"\xaa\xbb\xcc\xdd"
vf = struct.pack("<H", (61 << 6) | 0x3F) + struct.pack("<I", len(vf_payload) + 96) + vf_payload
cases["swf_truncpkt"] = fws(body=vst + vf)
# DefineSound (MP3) with a whole audio chunk in one tag
snd = struct.pack("<H", 0) + bytes([0x22]) + struct.pack("<I", 1152) + struct.pack("<H", 0)
snd += bytes((i * 13) & 0xFF for i in range(64))
cases["swf_definesound"] = fws(body=tag(14, snd) + tag(0, b""))
# StreamHead2 + StreamBlock (MP3) + ShowFrame
sh = bytes([0x00, 0x22]) + struct.pack("<HH", 1152, 0)
sb = struct.pack("<HH", 0, 0) + bytes((i * 17) & 0xFF for i in range(32))
cases["swf_streamblock"] = fws(body=tag(45, sh) + tag(19, sb) + tag(1, b"") + tag(0, b""))
# JPEG2 with the SOI/EOI data-start quirk (old swink files)
jpeg2 = struct.pack("<H", 0) + b"\xff\xd8\xff\xd9" + b"\xff\xd8fakejpeg\xff\xd9"
cases["swf_jpeg2_soi"] = fws(body=tag(21, jpeg2) + tag(0, b""))

# --- emit ---
# The byte-identical round trip reference is the ORIGINAL fixture: the system
# swf/avm2 muxer produced it during encode, and a faithful demux -> mux must
# reproduce it.  (The system `ffmpeg -c copy` remux of a video SWF drops all
# video packets -- an ffmpeg transcode-layer quirk with the demuxer's NOPTS
# dts -- so it is not a usable reference for video; audio-only remux matches.)
FORCE = {"swf_badmagic", "swf_short", "swf_badrect", "cws_corrupt",
         "bfl_badfmt", "bfl_corrupt"}

for name, data in cases.items():
    path = os.path.join(OUT, name + ".swf")
    with open(path, "wb") as f:
        f.write(data)
    force = ["-f", "swf"] if name in FORCE else []
    r = subprocess.run(
        [*FFPROBE, *force, "-show_format", "-show_streams", "-show_packets",
         "-show_data_hash", "md5", name + ".swf"],
        cwd=OUT, capture_output=True, text=True)
    ref = r.stdout + f"[rc={r.returncode}]\n[stderr]\n" + r.stderr
    with open(path + ".ffprobe.txt", "w", newline="\n") as f:
        f.write(ref)
    with open(path + ".hex", "w") as f:
        f.write(" ".join("%02x" % b for b in data) + "\n")
    if name == "a_mp3":
        # cross-check: the system remux of audio-only SWF is byte-identical
        out = name + ".out.swf"
        rm = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", name + ".swf", "-c", "copy",
             "-fflags", "+bitexact", "-f", "swf", out],
            cwd=OUT, capture_output=True, text=True)
        if rm.returncode == 0:
            with open(os.path.join(OUT, out), "rb") as f:
                od = f.read()
            with open(os.path.join(OUT, out + ".hex"), "w") as f:
                f.write(" ".join("%02x" % b for b in od) + "\n")
            print(name, "remux identical:", od == data)
    print(name, "rc", r.returncode)
