#!/bin/sh
# Regenerate the golden transcript (fixtures/oracle_filter_stack_internal.txt).
#
# Requires the configured FFmpeg 9.1 build tree (the swarm image keeps it at
# /home/vscode/ffmpeg9, --disable-asm --enable-static --disable-shared
# --disable-debug).  Adjust FF9 if it lives elsewhere.
set -e
FF9=${FF9:-/home/vscode/ffmpeg9}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/../fixtures/oracle_filter_stack_internal.txt}
mkdir -p /tmp/opencode/stack_oracle_build
gcc -O2 -fwrapv -I"$FF9" -I"$FF9/libavfilter" -I"$FF9/libavutil" \
    -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
    -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
    -DHAVE_AV_CONFIG_H -std=c17 \
    -o /tmp/opencode/stack_oracle_build/harness "$HERE/harness.c" \
    -Wl,--start-group \
    "$FF9/libavfilter/libavfilter.a" \
    "$FF9/libavutil/libavutil.a" \
    "$FF9/libswresample/libswresample.a" \
    "$FF9/libavcodec/libavcodec.a" \
    "$FF9/libavformat/libavformat.a" \
    "$FF9/libavdevice/libavdevice.a" \
    "$FF9/libswscale/libswscale.a" \
    -Wl,--end-group -lm -lbz2 -lcurl -llzma -lz -latomic -pthread
/tmp/opencode/stack_oracle_build/harness > "$OUT"
