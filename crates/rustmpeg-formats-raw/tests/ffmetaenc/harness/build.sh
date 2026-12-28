#!/bin/sh
# Regenerate the FFmetadata muxer oracle fixtures.
#
#   sh crates/rustmpeg-formats-raw/tests/ffmetaenc/harness/build.sh
#
# Compiles the verbatim libavformat/ffmetaenc.c (FFmpeg release/9.1) against
# the minimal stub headers in this directory and re-dumps
# tests/ffmetaenc/<name>.ffmeta + retcodes.txt.  Requires gcc.
set -e
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$(dirname "$here")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gcc -O2 -fwrapv -I"$here" "$here/ffmetaenc.c" "$here/harness.c" -o "$tmp/harness"
"$tmp/harness" "$out"
