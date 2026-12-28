#!/bin/sh
# Regenerate the framecrc muxer oracle fixtures.
#
#   sh crates/rustmpeg-formats-raw/tests/framecrcenc/harness/build.sh
#
# Compiles the verbatim libavformat/framecrcenc.c + framehash.c
# (FFmpeg release/9.1) against the minimal stub headers in this directory
# and re-dumps tests/framecrcenc/<name>.txt + retcodes.txt.  Requires gcc.
set -e
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$(dirname "$here")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gcc -O2 -fwrapv -I"$here" "$here/framecrcenc.c" "$here/framehash.c" "$here/harness.c" -o "$tmp/harness"
"$tmp/harness" "$out"
