#!/usr/bin/env python3
"""Craft the concat fixtures used by tests/oracle_raw_concatdec.rs.

concatdec (`libavformat/concatdec.c`) is a *virtual* demuxer: it reads a
`ffconcat version 1.0` script and splices the packets of the listed media
files onto one timeline.  The sub-files here are tiny YUV4MPEG2 clips
(detected by the `YUV4MPEG2` magic, demuxed by `yuv4mpegpipe`), which both
ffprobe 9.1 and the local `rustmpeg-formats-raw` demuxer set can open.

Each fixture lives in its own subdirectory `<name>/` holding the script
`concat.txt` and the sub-files it lists (`segN.y4m`, kept as
`<name>_segN.y4m.hex` next to the generator); the ffprobe reference is
`<name>.ffprobe.txt` (stdout + [stderr] + [rc=N]).  The script content is
also stored as `<name>.txt` for the Rust test to embed.

`duration` / `inpoint` / `outpoint` / `chapter` arguments go through
`av_parse_time(..., duration=1)`: a bare number is in *seconds*, so the
fixtures use the `us` suffix (or small second values) for microsecond
precision.

Run this from tests/concat/ with ffprobe 9.1 on PATH.
"""
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent


def y4m(frames, seed, w=2, h=2, fps="25:1"):
    """Tiny YUV4MPEG2 clip: w x h YUV420p, `frames` frames of 6 bytes."""
    out = bytearray()
    out += f"YUV4MPEG2 W{w} H{h} F{fps} Ip A1:1 C420\n".encode()
    for fr in range(frames):
        out += b"FRAME\n"
        for i in range(6):
            out.append((seed + fr * 6 + i) & 0xFF)
    return bytes(out)


# name -> (list of (subfile name, bytes), script body lines)
FIXTURES = {
    # Two clips, explicit durations: one-to-one stream matching, timestamp
    # shift, format duration, seekable.
    "concat_basic": (
        [("seg0.y4m", y4m(2, 0)), ("seg1.y4m", y4m(3, 10))],
        ["ffconcat version 1.0",
         "file seg0.y4m", "duration 1",
         "file seg1.y4m", "duration 2"],
    ),
    # Single clip.
    "concat_single": (
        [("seg0.y4m", y4m(2, 0))],
        ["ffconcat version 1.0",
         "file seg0.y4m", "duration 1"],
    ),
    # Three clips.
    "concat_three": (
        [("seg0.y4m", y4m(1, 0)), ("seg1.y4m", y4m(2, 10)), ("seg2.y4m", y4m(3, 20))],
        ["ffconcat version 1.0",
         "file seg0.y4m", "duration 1",
         "file seg1.y4m", "duration 2",
         "file seg2.y4m", "duration 3"],
    ),
    # inpoint / outpoint: file 0 stops at outpoint 0.04 s (1 frame).
    "concat_inpoint_outpoint": (
        [("seg0.y4m", y4m(4, 0)), ("seg1.y4m", y4m(2, 10))],
        ["ffconcat version 1.0",
         "file seg0.y4m", "inpoint 0", "outpoint 0.04",
         "file seg1.y4m", "duration 1"],
    ),
    # inpoint only: file 0 starts reading at 0.04 s (1 frame).
    "concat_inpoint": (
        [("seg0.y4m", y4m(3, 0))],
        ["ffconcat version 1.0",
         "file seg0.y4m", "inpoint 0.04", "duration 1"],
    ),
    # file_packet_meta -> AV_PKT_DATA_STRINGS_METADATA side data.
    "concat_file_packet_meta": (
        [("seg0.y4m", y4m(2, 0))],
        ["ffconcat version 1.0",
         "file seg0.y4m",
         "file_packet_meta key1 value1",
         "file_packet_meta key2 value2",
         "duration 1"],
    ),
    # stream / exact_stream_id -> MATCH_EXACT_ID stream matching.
    "concat_stream_exact_id": (
        [("seg0.y4m", y4m(2, 0)), ("seg1.y4m", y4m(2, 10))],
        ["ffconcat version 1.0",
         "stream", "exact_stream_id 0",
         "file seg0.y4m", "duration 1",
         "file seg1.y4m", "duration 1"],
    ),
    # chapter directives.
    "concat_chapter": (
        [("seg0.y4m", y4m(2, 0))],
        ["ffconcat version 1.0",
         "chapter 0 0 1",
         "chapter 1 1 2",
         "file seg0.y4m", "duration 2"],
    ),
    # Comments and blank lines are skipped (the version line must stay first:
    # concat_probe memcmps the first 20 bytes).
    "concat_comments": (
        [("seg0.y4m", y4m(1, 0))],
        ["ffconcat version 1.0",
         "# a comment", "",
         "file seg0.y4m", "duration 1"],
    ),
    # Error: no file directive -> AVERROR_INVALIDDATA / ffprobe rc=1.
    "concat_nofile": (
        [],
        ["ffconcat version 1.0"],
    ),
    # Error: wrong version.
    "concat_badversion": (
        [("seg0.y4m", y4m(1, 0))],
        ["ffconcat version 1.1",
         "file seg0.y4m"],
    ),
}


def capture(relpath):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_packets", "-show_chapters", relpath]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + ".hex")).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                       newline='\n')


def main():
    for name, (segs, lines) in FIXTURES.items():
        subdir = HERE / name
        if subdir.exists():
            shutil.rmtree(subdir)
        subdir.mkdir()
        for suffix, data in segs:
            (subdir / suffix).write_bytes(data)
            write_hex(f"{name}_{suffix}", data)
        script = "\n".join(lines) + "\n"
        (subdir / "concat.txt").write_text(script, newline='\n')
        (HERE / f"{name}.txt").write_text(script, newline='\n')
        ref = capture(f"{name}/concat.txt")
        (HERE / f"{name}.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}: {len(segs)} segments, ffprobe rc={rc}")


if __name__ == "__main__":
    main()
