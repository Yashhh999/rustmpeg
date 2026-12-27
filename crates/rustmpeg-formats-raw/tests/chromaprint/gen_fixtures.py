#!/usr/bin/env python3
"""Generate the chromaprint muxer oracle fixtures from the system ffmpeg 9.1.

For each fixture:
  1. Render deterministic PCM with lavfi aevalsrc -> pcm_s16le -> s16le.
  2. Feed the raw s16le file to the chromaprint muxer (s16le demuxer,
     -c:a pcm_s16le) with -fp_format raw / compressed / base64.
  3. Write the PCM and the three outputs as hex/text next to this script.

Requires the Gyan FFmpeg 9.1 full build (--enable-chromaprint) on PATH.
The chromaprint engine is chunk-boundary independent (libchromaprint >= 1.6.1
carries partial frames across chromaprint_feed calls), so the packetization of
the s16le demuxer does not affect the fingerprints.
"""
import os
import struct
import subprocess
import sys

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
OUT = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.path.dirname(OUT), "..", "..", "target", "chromaprint-fixtures")

os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)


def run(args):
    r = subprocess.run(args, capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        raise SystemExit(f"failed: {args}")
    return r


def hexdump(path, data):
    with open(path, "w", newline="\n") as f:
        f.write(" ".join(f"{b:02x}" for b in data))
        f.write("\n")


def render_pcm(name, exprs, sample_rate, duration, channels):
    raw = os.path.join(TMP, name + ".raw")
    expr = "|".join(exprs)
    src = f"aevalsrc=exprs='{expr}':s={sample_rate}:d={duration}"
    run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", src,
         "-c:a", "pcm_s16le", "-f", "s16le", raw])
    with open(raw, "rb") as f:
        data = f.read()
    return data


def mux(pcm_path, sample_rate, channels, fp_format, out_path, extra=None):
    args = [FFMPEG, "-y", "-v", "error",
            "-f", "s16le", "-ar", str(sample_rate), "-ac", str(channels),
            "-i", pcm_path, "-c:a", "pcm_s16le",
            "-f", "chromaprint", "-fp_format", fp_format]
    if extra:
        args += extra
    args.append(out_path)
    run(args)
    with open(out_path, "rb") as f:
        return f.read()


def write_fixture(name, pcm, raw, comp, b64):
    hexdump(os.path.join(OUT, name + ".pcm.hex"), pcm)
    hexdump(os.path.join(OUT, name + ".raw.hex"), raw)
    hexdump(os.path.join(OUT, name + ".compressed.hex"), comp)
    with open(os.path.join(OUT, name + ".base64.txt"), "w", newline="\n") as f:
        f.write(b64.decode("ascii").rstrip("\n") + "\n")
    fp = struct.unpack("<%dI" % (len(raw) // 4), raw)
    print(f"{name}: pcm={len(pcm)} raw={len(raw)} comp={len(comp)} b64={len(b64)} fp[{len(fp)}]")


def fixture(name, exprs, sample_rate, channels, duration, extra=None):
    pcm = render_pcm(name, exprs, sample_rate, duration, channels)
    pcm_path = os.path.join(TMP, name + ".raw")
    raw = mux(pcm_path, sample_rate, channels, "raw", os.path.join(TMP, name + ".rawfp"), extra)
    comp = mux(pcm_path, sample_rate, channels, "compressed", os.path.join(TMP, name + ".comp"), extra)
    b64 = mux(pcm_path, sample_rate, channels, "base64", os.path.join(TMP, name + ".b64"), extra)
    write_fixture(name, pcm, raw, comp, b64)


# 1. Chirp + tone mix, 11025 Hz mono: exercises the plain pipeline with a
# non-stationary signal so consecutive fingerprint items differ.
fixture(
    "tone_11025_mono",
    ["sin(440*2*PI*t)+0.5*sin(2*PI*(200*t+300*t*t))+0.25*sin(3000*2*PI*t)"],
    11025, 1, 4,
)

# 2. 8000 Hz stereo: downmix (L+R)/2 then internal avresample 8000->11025.
fixture(
    "tone_8000_stereo",
    [
        "sin(440*2*PI*t)+0.5*sin(2*PI*(200*t+300*t*t))",
        "0.8*sin(440*2*PI*t)+0.3*sin(2*PI*(150*t+250*t*t))",
    ],
    8000, 2, 3,
)

# 3. TEST4 (algorithm 3) with 1 s leading silence, silence_threshold=100.
fixture(
    "silence_test4",
    ["if(lt(t,1),0,sin(440*2*PI*(t-1))+0.5*sin(2*PI*(200*(t-1)+300*(t-1)*(t-1))))"],
    11025, 1, 4,
    extra=["-algorithm", "3", "-silence_threshold", "100"],
)

# 4. 1 s of silence: shorter than the 28666-sample pipeline delay -> empty fp.
fixture(
    "short_empty",
    ["0"],
    11025, 1, 1,
)

# 5-6. The same PCM as tone_11025_mono through TEST1 (classifiers) and
# TEST5 (2048-sample frames). The PCM file is shared with tone_11025_mono.
for algo, tag in [(0, "test1"), (4, "test5")]:
    name = f"tone_11025_mono_{tag}"
    pcm_path = os.path.join(TMP, "tone_11025_mono.raw")
    raw = mux(pcm_path, 11025, 1, "raw", os.path.join(TMP, name + ".rawfp"), ["-algorithm", str(algo)])
    comp = mux(pcm_path, 11025, 1, "compressed", os.path.join(TMP, name + ".comp"), ["-algorithm", str(algo)])
    b64 = mux(pcm_path, 11025, 1, "base64", os.path.join(TMP, name + ".b64"), ["-algorithm", str(algo)])
    with open(os.path.join(OUT, name + ".raw.hex"), "w", newline="\n") as f:
        f.write(" ".join(f"{b:02x}" for b in raw) + "\n")
    with open(os.path.join(OUT, name + ".compressed.hex"), "w", newline="\n") as f:
        f.write(" ".join(f"{b:02x}" for b in comp) + "\n")
    with open(os.path.join(OUT, name + ".base64.txt"), "w", newline="\n") as f:
        f.write(b64.decode("ascii").rstrip("\n") + "\n")
    fp = struct.unpack("<%dI" % (len(raw) // 4), raw)
    print(f"{name}: raw={len(raw)} comp={len(comp)} b64={len(b64)} fp[{len(fp)}]")

# 7. TEST3 (chroma interpolation is dead code in 1.6.2; frame_overlap 0 ->
# 77824-sample delay) needs 8 s of audio to produce a non-empty fingerprint.
name = "tone_11025_mono_test3"
pcm = render_pcm(name, ["sin(440*2*PI*t)+0.5*sin(2*PI*(200*t+300*t*t))+0.25*sin(3000*2*PI*t)"], 11025, 8, 1)
pcm_path = os.path.join(TMP, name + ".raw")
raw = mux(pcm_path, 11025, 1, "raw", os.path.join(TMP, name + ".rawfp"), ["-algorithm", "2"])
comp = mux(pcm_path, 11025, 1, "compressed", os.path.join(TMP, name + ".comp"), ["-algorithm", "2"])
b64 = mux(pcm_path, 11025, 1, "base64", os.path.join(TMP, name + ".b64"), ["-algorithm", "2"])
write_fixture(name, pcm, raw, comp, b64)

print("done")
