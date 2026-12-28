#!/bin/bash
# Rebuild the verbatim-C oracle harness and regenerate the transcript.
#
# The harness #includes the byte-identical release/9.1
# libavfilter/vsrc_testsrc_vulkan.c (md5 5e473f38d95b98f234118b21c930c0cb)
# and compiles it against the static FFmpeg 9.1 build at /home/vscode/ffmpeg9
# (configured --disable-asm --enable-static --disable-shared, git 08fe207,
# CONFIG_VULKAN=0).  The stub vulkan_filter.h provides the Vulkan type
# subset; harness.c provides the recording ff_vk_* stubs.
#
# The harness binary is built in a temporary directory (not committed).
set -e
FF9=/home/vscode/ffmpeg9
DIR=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d /tmp/opencode/tsrcv_oracle_build.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
gcc -O2 -fwrapv -I"$DIR" -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
    -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
    -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
    -DHAVE_AV_CONFIG_H -std=c17 \
    "$DIR/harness.c" $FF9/libavfilter/libavfilter.a \
    $FF9/libavformat/libavformat.a $FF9/libavcodec/libavcodec.a \
    $FF9/libswscale/libswscale.a $FF9/libswresample/libswresample.a \
    $FF9/libavutil/libavutil.a \
    -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o "$TMP/harness"
"$TMP/harness" > "$DIR/../fixtures/oracle_filter_vsrc_testsrc_vulkan.txt"
