#!/bin/sh
# Regenerate probe_corpus.txt from the verbatim C harness.
#
# Requires the FFmpeg release/9.1 source tree and static install
# (override with FFMPEG_SRC / FFMPEG_INST), gcc and python3.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
FFMPEG_SRC=${FFMPEG_SRC:-/home/vscode/ffmpeg9}
FFMPEG_INST=${FFMPEG_INST:-/home/vscode/ffmpeg9-inst}
WORK=${TMPDIR:-/tmp}/img2dec-oracle-regen
mkdir -p "$WORK"

gcc -O2 -fwrapv -Wall -DHAVE_AV_CONFIG_H -I"$FFMPEG_SRC" \
    -o "$WORK/img2dec_probe_oracle" "$HERE/img2dec_probe_oracle.c" \
    -L"$FFMPEG_INST/lib" \
    -lavformat -lavcodec -lavutil -lswresample -lswscale \
    -lm -pthread -lz -llzma -lcurl -lbz2 -latomic

python3 "$HERE/gen_probe_corpus.py" > "$WORK/corpus.bin"
"$WORK/img2dec_probe_oracle" < "$WORK/corpus.bin" > "$HERE/probe_corpus.txt"

echo "wrote $HERE/probe_corpus.txt"
