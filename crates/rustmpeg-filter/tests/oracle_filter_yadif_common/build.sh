#!/bin/sh
# Regenerate the yadif_common oracle transcript from the verbatim upstream C.
#
# Requires a configured FFmpeg release/9.1 build tree with static libs
# (the reference tree used for the committed fixtures):
#   /home/vscode/ffmpeg9   (git 08fe207, --disable-asm --enable-static
#                           --disable-shared, -DHAVE_AV_CONFIG_H)
#
# Usage:  sh build.sh [FF9]
#   FF9 defaults to /home/vscode/ffmpeg9.  Writes the transcript to
# stdout and diffs it against the committed fixture, so a non-zero exit
# means the Rust port's oracle is stale.

set -e
FF9=${1:-/home/vscode/ffmpeg9}
HERE=$(cd "$(dirname "$0")" && pwd)
FIX=$HERE/../fixtures
CFLAGS="-O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
-D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
-D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
-DHAVE_AV_CONFIG_H -std=c17"
LIBS="$FF9/libavutil/libavutil.a \
-lm -lbz2 -lcurl -llzma -lz -latomic -pthread"
OUT=${TMPDIR:-/tmp}/rustmpeg_yadif_common_oracle
mkdir -p "$OUT"

gcc $CFLAGS -c "$FF9/libavfilter/yadif_common.c" -o "$OUT/yadif_common.o"
gcc $CFLAGS "$HERE/harness.c" "$OUT/yadif_common.o" $LIBS -o "$OUT/harness"

"$OUT/harness" > "$OUT/transcript.txt"

if [ -f "$FIX/oracle_filter_yadif_common.txt" ]; then
    diff -u "$FIX/oracle_filter_yadif_common.txt" "$OUT/transcript.txt"
    echo "fixtures match the C oracle"
else
    echo "no fixture yet; transcript at $OUT/transcript.txt"
fi
