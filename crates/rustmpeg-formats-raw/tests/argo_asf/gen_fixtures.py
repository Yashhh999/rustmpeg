#!/usr/bin/env python3
"""Build the Argonaut Games ASF fixtures used by tests/oracle_argo_asf.rs.

Argo ASF has a real muxer in FFmpeg 9.1, so the reference files are produced
by `ffmpeg -c:a adpcm_argo -f argo_asf` from a PCM WAV, then probed with
ffprobe. The Rust test demuxes each file, re-muxes its packets and requires
byte-identical output.

Muxer variants (name resolution):
  asf_mono.asf    name from the output basename ("asf_mono", 8 chars)
  asf_stereo.asf  name from the basename, truncated to 8 ("asf_stere")
  asf_v11.asf     -version_major 1 -version_minor 1
  asf_named.asf   -name CUSTOM
  asf_title.asf   -metadata title=TITLE

Hand-built demuxer edge cases follow the header logic of argo_asf.c.

Run this from tests/argo_asf/ with ffmpeg/ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
TMP = HERE / "_tmp"

TAG = b"ASF\0"


def pcm_wav(path, rate, channels, seconds=1):
    layout = "mono" if channels == 1 else "stereo"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
         f"sine=frequency=440:sample_rate={rate}:duration={seconds}",
         "-af", f"aformat=channel_layouts={layout}", "-c:a", "pcm_s16le", "-y",
         str(path)], check=True)


def mux(out, src, extra=()):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-c:a", "adpcm_argo", "-f", "argo_asf", *extra, "-y", str(out)],
        check=True)
    return out.read_bytes()


def file_header(magic=TAG, vmaj=2, vmin=1, chunks=1, offset=24, name=b"test\0\0\0\0"):
    return struct.pack("<IHHII", struct.unpack("<I", magic)[0], vmaj, vmin,
                       chunks, offset) + name


def chunk_header(blocks=4, samples=32, unk1=0, rate=22050, unk2=0xFFFF, flags=0x0D):
    return struct.pack("<IIIHH I", blocks, samples, unk1, rate, unk2, flags)


def blocks(n, ch=1):
    # n blocks of 17 bytes (mono) / 34 bytes (stereo)
    return bytes((i * 13 + 5) & 0xFF for i in range(n * 17 * ch))


def main():
    TMP.mkdir(exist_ok=True)
    mono = TMP / "mono.wav"
    stereo = TMP / "stereo.wav"
    pcm_wav(mono, 22050, 1)
    pcm_wav(stereo, 44100, 2, seconds=0.25)

    fixtures = {}
    muxed = {
        "asf_mono": (mono, ()),
        "asf_stereo": (stereo, ()),
        "asf_v11": (mono, ("-version_major", "1", "-version_minor", "1")),
        "asf_named": (mono, ("-name", "CUSTOM")),
        "asf_title": (mono, ("-metadata", "title=TITLE")),
    }
    for name, (src, extra) in muxed.items():
        out = TMP / f"{name}.asf"
        fixtures[name] = mux(out, src, extra)

    # Hand-built demuxer edge cases.
    hdr = file_header()
    fixtures["asf_bad_samples"] = hdr + chunk_header(blocks=2, samples=31) + blocks(2)
    fixtures["asf_bad_flags"] = hdr + chunk_header(blocks=2, flags=0) + blocks(2)
    fixtures["asf_multi_chunk"] = file_header(chunks=2) + chunk_header(blocks=2) + blocks(2)
    fixtures["asf_bad_offset"] = file_header(offset=20) + chunk_header(blocks=2) + blocks(2)
    fixtures["asf_truncated"] = hdr + chunk_header(blocks=10) + blocks(3)
    fixtures["asf_short_header"] = hdr[:10]
    fixtures["asf_probe_unknown"] = file_header(vmaj=3, vmin=0) + chunk_header() + blocks(2)
    fixtures["asf_probe_none"] = file_header(magic=b"ASX\0") + chunk_header() + blocks(2)

    for name, data in fixtures.items():
        path = TMP / f"{name}.asf"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path)
        (HERE / f"{name}.asf.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.asf: {len(data)} bytes, ffprobe rc={rc}")

    for f in TMP.iterdir():
        f.unlink()
    TMP.rmdir()
    return 0


def capture(path):
    args = ["ffprobe", "-hide_banner", "-f", "argo_asf", "-show_format",
            "-show_streams", "-show_packets", path.name]
    r = subprocess.run(args, cwd=TMP, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + ".asf.hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                            newline='\n')


if __name__ == "__main__":
    sys.exit(main())
