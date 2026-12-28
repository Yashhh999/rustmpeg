#!/usr/bin/env python3
"""Generate the image2 muxer fixtures used by tests/oracle_raw_img2enc.rs.

Run from tests/img2enc/ with ffmpeg 9.1 (release/9.1, commit 08fe207) and
gcc on PATH. Everything is deterministic:

* ``fixtures/input.{rgb,yuv,gray}`` are synthetic raw frames.
* ``fixtures/<case>/`` are the exact bytes written by the system ffmpeg 9.1
  image2 / image2pipe muxers for the same packets the Rust test feeds its
  port (rawvideo passthrough, or the fits encoder for the nested-muxer
  case).
* ``query_codec_oracle.expected`` is the stdout of the gcc-compiled
  verbatim-C harness ``query_codec_oracle.c`` (IMG_TAGS + query_codec +
  set_file_mtime integer math).
* ``codec_id_values.h`` is the release/9.1 AVCodecID enum subset used by
  the C harness (generated from libavcodec/codec_id.h).
"""
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
FIX = HERE / "fixtures"
FFMPEG = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"


def run(args, **kw):
    print("+", " ".join(str(a) for a in args))
    subprocess.run([str(a) for a in args], check=True, **kw)


def write(name, data):
    (FIX / name).write_bytes(data)


def main():
    for d in [
        "pattern",
        "start_number",
        "update",
        "frame_pts",
        "atomic",
        "split",
        "pipe",
        "fits_pipe",
        "update_filemtime",
    ]:
        (FIX / d).mkdir(parents=True, exist_ok=True)

    # 4x2 rgb24, 3 frames; 4x2 yuv420p, 3 frames; 4x2 gray8, 3 frames.
    rgb = bytes((i * 7 + 3) & 0xFF for i in range(4 * 2 * 3 * 3))
    yuv = bytes((i * 11 + 5) & 0xFF for i in range(12 * 3))
    gray = bytes((i * 13 + 7) & 0xFF for i in range(8 * 3))
    write("input.rgb", rgb)
    write("input.yuv", yuv)
    write("input.gray", gray)

    raw = [
        "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "4x2",
        "-i", FIX / "input.rgb", "-c:v", "rawvideo",
    ]
    raw_yuv = [
        "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "4x2",
        "-i", FIX / "input.yuv", "-c:v", "rawvideo",
    ]
    raw_gray = [
        "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", "4x2",
        "-i", FIX / "input.gray", "-c:v", "fits",
    ]

    run([FFMPEG] + raw + ["-f", "image2", FIX / "pattern/out%03d.ppm"])
    run([FFMPEG] + raw + ["-start_number", "5", "-f", "image2",
                          FIX / "start_number/sn%03d.ppm"])
    run([FFMPEG] + raw + ["-update", "1", "-f", "image2",
                          FIX / "update/upd.ppm"])
    run([FFMPEG] + raw + ["-frame_pts", "1", "-f", "image2",
                          FIX / "frame_pts/pt%03d.ppm"])
    run([FFMPEG] + raw + ["-atomic_writing", "1", "-f", "image2",
                          FIX / "atomic/at%03d.ppm"])
    run([FFMPEG] + raw_yuv + ["-f", "image2", FIX / "split/out%03d.y"])
    run([FFMPEG] + raw + ["-update_filemtime", "1",
                          "-metadata", "creation_time=2020-01-02T03:04:05Z",
                          "-f", "image2", FIX / "update_filemtime/um%03d.ppm"])

    with open(FIX / "pipe/pipe.bin", "wb") as out:
        run([FFMPEG] + raw + ["-f", "image2pipe", "pipe:1"], stdout=out)
    with open(FIX / "fits_pipe/fits_pipe.bin", "wb") as out:
        run([FFMPEG] + raw_gray + ["-f", "image2pipe", "pipe:1"], stdout=out)
    # The fits encoder packets themselves (rawvideo muxer = passthrough),
    # one 2880-byte packet per frame.
    run([FFMPEG] + raw_gray + ["-f", "rawvideo", FIX / "fits.packets"])

    # Verbatim-C oracle: gcc -O2 -fwrapv, dump deterministic I/O.
    gcc = shutil.which("gcc")
    if gcc:
        exe = HERE / "query_codec_oracle.bin"
        run([gcc, "-O2", "-fwrapv", "-o", exe,
             HERE / "query_codec_oracle.c"])
        out = subprocess.run([str(exe)], check=True, capture_output=True).stdout
        (HERE / "query_codec_oracle.expected").write_bytes(out)
        exe.unlink()
    else:
        print("gcc not found; keeping the committed query_codec_oracle.expected")

    return 0


if __name__ == "__main__":
    sys.exit(main())
