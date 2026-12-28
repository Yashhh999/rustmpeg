#!/bin/sh
# Regenerate the f_segment oracle fixtures from the verbatim upstream C.
#
# Requires a configured FFmpeg release/9.1 build tree with static libs
# (the reference tree used for the committed fixtures):
#   /home/vscode/ffmpeg9   (git 08fe207, --disable-asm --enable-static
#                           --disable-shared, -DHAVE_AV_CONFIG_H)
#
# Usage:  sh build.sh [FF9]
#   FF9 defaults to /home/vscode/ffmpeg9.  Writes the two transcripts to
#   stdout files next to this script and diffs them against the committed
#   fixtures, so a non-zero exit means the Rust port's oracle is stale.

set -e
FF9=${1:-/home/vscode/ffmpeg9}
HERE=$(cd "$(dirname "$0")" && pwd)
FIX=$HERE/../fixtures
CFLAGS="-O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
-D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
-D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
-DHAVE_AV_CONFIG_H -std=c17"
LIBS="$FF9/libavfilter/libavfilter.a $FF9/libavformat/libavformat.a \
$FF9/libavcodec/libavcodec.a $FF9/libswscale/libswscale.a \
$FF9/libswresample/libswresample.a $FF9/libavutil/libavutil.a \
-lm -lbz2 -lcurl -llzma -lz -latomic -pthread"
OUT=${TMPDIR:-/tmp}/rustmpeg_f_segment_oracle
mkdir -p "$OUT"

gcc $CFLAGS "$HERE/harness_unit.c" $LIBS -o "$OUT/harness_unit"
gcc $CFLAGS "$HERE/harness_graph.c" $LIBS -o "$OUT/harness_graph"

"$OUT/harness_unit"  > "$OUT/unit.txt"
"$OUT/harness_graph" > "$OUT/graph.txt"

diff -u "$FIX/oracle_filter_f_segment_unit.txt"  "$OUT/unit.txt"
diff -u "$FIX/oracle_filter_f_segment_graph.txt" "$OUT/graph.txt"
echo "fixtures match the C oracle"
