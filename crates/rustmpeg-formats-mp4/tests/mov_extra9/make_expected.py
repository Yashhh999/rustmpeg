#!/usr/bin/env python3
"""Generate <fixture>.expected from system ffprobe 9.1.

Commands:
  ffprobe -v error -show_streams -show_packets -of json <fixture>
  ffprobe -v error -show_entries stream=extradata -show_data -of json <fixture>
"""
import json
import re
import subprocess
import sys
from pathlib import Path


def run_json(args):
    out = subprocess.check_output(args)
    return json.loads(out.decode("utf-8", "replace"))


def parse_extradata(dump):
    if not dump or dump == "N/A":
        return ""
    data = bytearray()
    for line in dump.splitlines():
        m = re.match(r"^[0-9a-f]{8}: ((?:[0-9a-f]{2,4} ?)+)", line)
        if not m:
            continue
        groups = m.group(1).strip().split()
        text = "".join(groups)
        if len(text) % 2:
            # ffprobe prints the nibble-aligned tail; take whole bytes only
            text = text[:-1]
        data.extend(bytes.fromhex(text))
    return data.hex()


def main(directory):
    d = Path(directory)
    for name in [
        "multi_stsd.m4a",
        "multi_stsd_alt.m4a",
        "multi_stsd_first2.m4a",
        "multi_stsd_video.mp4",
    ]:
        path = d / name
        info = run_json([
            "ffprobe", "-v", "error", "-show_streams", "-show_packets", "-of", "json", str(path)
        ])
        ed = run_json([
            "ffprobe", "-v", "error", "-show_entries", "stream=extradata",
            "-show_data", "-of", "json", str(path)
        ])
        lines = []
        for i, st in enumerate(info["streams"]):
            lines.append(f"stream.{i}.codec_name={st.get('codec_name','')}")
            lines.append(f"stream.{i}.extradata_size={st.get('extradata_size',0)}")
            extra = ed["streams"][i].get("extradata", "")
            hexstr = parse_extradata(extra)
            lines.append(f"stream.{i}.extradata={hexstr}")
        for n, pkt in enumerate(info["packets"]):
            skip = 0
            discard = 0
            new_extra = 0
            for sd in pkt.get("side_data_list", []):
                if sd.get("side_data_type") == "Skip Samples":
                    skip = sd.get("skip_samples", 0)
                    discard = sd.get("discard_padding", 0)
                elif sd.get("side_data_type") == "New Extradata":
                    new_extra = 1
            lines.append(
                f"packet.{n}={pkt['pts']},{pkt['dts']},{pkt['duration']},{pkt['size']},"
                f"{pkt['pos']},{pkt['flags']},{skip},{discard},{new_extra}"
            )
        out = d / (path.stem + ".expected")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
