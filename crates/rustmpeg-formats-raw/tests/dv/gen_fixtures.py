#!/usr/bin/env python3
"""Generate the DV fixtures for oracle_raw_dv.rs.

Real DV streams are produced with the live FFmpeg 9.1 binary
(`/usr/local/bin/ffmpeg`, release/9.1) through the `dv` muxer; the
crafted edge-case files (header-scan marker, truncated frame, 12-bit
quantization, invalid audio packs, ...) are derived from those by
byte surgery in this script so the differential C-harness oracle can
replay them deterministically.

Usage: python3 gen_fixtures.py [ffmpeg] [outdir]
"""
import os
import struct
import subprocess
import sys

FFMPEG = sys.argv[1] if len(sys.argv) > 1 else "/usr/local/bin/ffmpeg"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def gen(name, size, rate, pix, ar, ac, frames, timecode=None, two_audio=False):
    """One video stream + one (or two) sine audio stream(s) into the dv muxer."""
    out = os.path.join(OUT, name + ".dv")
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}",
    ]
    # The dv muxer consumes audio bytes from a fifo ignoring audio timestamps,
    # so at 59.94/50 fps (where video DTS outruns the 1024-sample PCM packets)
    # the audio input is shifted earlier to keep the interleaver fed.
    cmd += ["-itsoffset", "-0.1"]
    cmd += [
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={ar}:duration=2",
    ]
    if two_audio:
        cmd += ["-itsoffset", "-0.1", "-f", "lavfi", "-i", f"sine=frequency=880:sample_rate={ar}:duration=2"]
    cmd += [
        "-frames:v", str(frames),
        "-c:v", "dvvideo", "-pix_fmt", pix,
        "-c:a", "pcm_s16le", "-ar", str(ar), "-ac", "2",
    ]
    if two_audio:
        cmd += ["-map", "0:v", "-map", "1:a", "-map", "2:a"]
    if timecode:
        cmd += ["-timecode", timecode]
    cmd += ["-f", "dv", out]
    run(cmd)


# --- real DV streams (one per profile / audio-rate combination) ---
gen("ntsc_48k", "720x480", "30000/1001", "yuv411p", 48000, 2, 4, timecode="01:02:03:04")
gen("pal_48k", "720x576", "25", "yuv420p", 48000, 2, 4)
gen("pal_44k", "720x576", "25", "yuv411p", 44100, 2, 3)
gen("pal_32k", "720x576", "25", "yuv411p", 32000, 2, 3)
gen("dvcpro50_4ch", "720x480", "30000/1001", "yuv422p", 48000, 2, 3, two_audio=True)
gen("hdv_1080i60", "1280x1080", "30000/1001", "yuv422p", 48000, 2, 2)
gen("hdv_720p60", "960x720", "60000/1001", "yuv422p", 48000, 2, 2)
gen("pal_1080i50", "1440x1080", "25", "yuv422p", 48000, 2, 2)


def read(name):
    with open(os.path.join(OUT, name + ".dv"), "rb") as f:
        return bytearray(f.read())


def write(name, data):
    with open(os.path.join(OUT, name + ".dv"), "wb") as f:
        f.write(data)


# Audio source pack (DV_AUDIO_SOURCE, c=0) lives at 80*6 + 80*16*3 + 3 in
# every frame; dv_extract_pack returns it for c=0, so it is the only pack
# the extractors ever read.
AUDIO_SOURCE_PACK = 80 * 6 + 80 * 16 * 3 + 3


def patch_frames(name, frame_size, patch, first_only=False):
    """Apply patch(byte, frame_index) to the audio source pack of every
    frame (or just frame 0 when first_only)."""
    d = read(name)
    nframes = len(d) // frame_size
    for f in range(nframes if not first_only else 1):
        patch(d, f * frame_size + AUDIO_SOURCE_PACK)
    return d


# --- crafted: 12-bit nonlinear quantization (quant=1) on PAL 32 kHz.
#     The demuxer promotes ach 1 -> 2 for (quant && freq == 2), so two audio
#     streams are created; the PCM is the 12-bit de-shuffle of the same bytes.
write("quant12", patch_frames("pal_32k", 144000,
      lambda d, off: d.__setitem__(off + 4, (d[off + 4] & 0xF8) | 1)))

# --- crafted: unsupported quantization (quant=2): dv_extract_audio returns
#     -1 (ignored by produce_packet) so the queued audio is the stale buffer.
write("badquant", patch_frames("pal_32k", 144000,
      lambda d, off: d.__setitem__(off + 4, (d[off + 4] & 0xF8) | 2)))

# --- crafted: invalid stype (4 > 3) in every frame: audio_info sets ach = 0,
#     no audio stream is ever created.
write("badstype", patch_frames("pal_48k", 144000,
      lambda d, off: d.__setitem__(off + 3, (d[off + 3] & 0xE0) | 4)))

# --- crafted: stype 1 (the [1,0,2,4] table hole) in every frame: ach = 0.
write("stype1", patch_frames("pal_48k", 144000,
      lambda d, off: d.__setitem__(off + 3, (d[off + 3] & 0xE0) | 1)))

# --- crafted: invalid frequency index (3) in every frame: audio_info
#     returns 0 early (c->ach keeps its previous value, 0 here).
write("badfreq", patch_frames("pal_48k", 144000,
      lambda d, off: d.__setitem__(off + 4, (d[off + 4] & 0xC7) | (3 << 3))))

# --- crafted: invalid stype only in frame 0: the audio stream is created
#     dynamically on frame 1 (AVFMTCTX_NOHEADER path).
write("badstype_mid", patch_frames("pal_48k", 144000,
      lambda d, off: d.__setitem__(off + 3, (d[off + 3] & 0xE0) | 4),
      first_only=True))

# --- crafted: valid audio in frame 0, invalid frequency from frame 1 on:
#     c->ach stays 1 (stale), audio_info returns size 0 so the queued audio
#     packets have size 0 and are skipped by avpriv_dv_get_packet.
d = read("pal_48k")
for f in range(1, len(d) // 144000):
    off = f * 144000 + AUDIO_SOURCE_PACK
    d[off + 4] = (d[off + 4] & 0xC7) | (3 << 3)
write("badfreq_mid", d)

# --- crafted: header-scan marker path.  The scan loop must not see
#     0x1f07003f before the 0x003f0700 marker; 80 bytes later the
#     0xff3f0701 state triggers the -163 seek-back and the real DV frame
#     is found at offset 84 (the seek to -79 fails, position stays 84).
base = read("ntsc_48k")
frame = bytes(base[:120000])
crafted = bytearray(84)
crafted[0:4] = struct.pack(">I", 0x003F0700)
crafted[80:84] = struct.pack(">I", 0xFF3F0701)
crafted += frame
# second frame so the packet loop has more than one frame
crafted += bytes(base[120000:240000])
write("marker", crafted)

# --- crafted: truncated final frame (short avio_read; produce_packet is
#     still told buf_size = frame_size, so the stale buffer tail is used).
d = read("ntsc_48k")
write("truncated", d[: 3 * 120000 + 100000])

# --- crafted: sample rate changes 48000 -> 44100 from frame 1 on: the
#     audio stream already exists, so avpriv_dv_get_packet emits an
#     AV_PKT_DATA_PARAM_CHANGE side data (ff_add_param_change).
d = read("pal_48k")
for f in range(1, len(d) // 144000):
    off = f * 144000 + AUDIO_SOURCE_PACK
    d[off + 4] = (d[off + 4] & 0xC7) | (1 << 3)  # freq = 1 (44.1 kHz)
write("srchange", d)

# --- crafted: timecode pack removed (byte 86 != 0x13): dv_extract_timecode
#     returns 0, no "timecode" metadata is set.
d = read("ntsc_48k")
d[80 * 1 + 3 + 3] = 0
write("notc", d)

# --- crafted: header-scan marker with a SUCCESSFUL -163 seek-back: the
#     0x003f0700 marker sits at offset 100 (marker_pos 104), 0xff3f0701 at
#     180 (pos 184, 184-104 == 80), so the seek lands at offset 21 and the
#     "frame" is profiled from there (all-zero packs -> NTSC profile by
#     accident; the trailing short frame exercises the stale-buffer tail).
crafted = bytearray(200000)
crafted[100:104] = struct.pack(">I", 0x003F0700)
crafted[180:184] = struct.pack(">I", 0xFF3F0701)
write("marker2", crafted)

# --- crafted: valid DV header but the file ends before DV_PROFILE_BYTES:
#     ffio_read_size reports the short read as AVERROR_INVALIDDATA.
crafted = bytearray(100)
crafted[0:4] = struct.pack(">I", 0x1F07003F)
write("shortheader", crafted)

# --- crafted: DV header present but no profile matches (dsf 0 / stype 31):
#     av_dv_frame_profile returns NULL -> AVERROR_INVALIDDATA.
crafted = bytearray(480)
crafted[0:4] = struct.pack(">I", 0x1F07003F)
crafted[80 * 5 + 48 + 3] = 0x1F
write("badprofile", crafted)

# --- crafted: no DV header at all / empty / tiny.
write("noheader", bytes(1000))
write("empty", b"")
write("short", b"\x1f\x07\x00")

print("fixtures written to", OUT)
