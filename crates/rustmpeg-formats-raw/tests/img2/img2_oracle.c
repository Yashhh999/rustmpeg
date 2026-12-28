/*
 * Oracle harness for libavformat/img2.c (FFmpeg release/9.1, 08fe207).
 * Compiled verbatim with gcc -O2 -fwrapv (gcc 12.2.0, Debian 12).
 *
 * Exact dev-time build against the unmodified release/9.1 tree:
 *   gcc -O2 -fwrapv -Wall -I/home/vscode/ffmpeg9 \
 *       img2_oracle.c /home/vscode/ffmpeg9/libavformat/img2.c \
 *       -o img2_oracle /home/vscode/ffmpeg9/libavutil/libavutil.a -lm -lpthread
 *   ./img2_oracle > img2_oracle.txt
 *
 * Dumps deterministic I/O for the Rust port to replay.
 *
 * Sections:
 *   TAG  <id> <str>          - one row of ff_img_tags[] (stops at id==0)
 *   TERM <id> <str>          - the terminating {AV_CODEC_ID_NONE,""} row
 *   GUESS <hexfilename> <id> - ff_guess_image2_codec(filename)
 *   SC <hexa> <hexb> <r>     - av_strcasecmp(a,b)
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include "libavformat/img2.h"
#include "libavformat/internal.h" /* ff_guess_image2_codec */
#include "libavutil/avstring.h"

static void hexdump(const unsigned char *s, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        printf("%02x", s[i]);
}

/* filenames exercised through ff_guess_image2_codec */
static const char *guess_names[] = {
    /* every extension in the table, lowercase */
    "file.jpeg", "file.jpg", "file.jps", "file.mpo", "file.ljpg", "file.jls",
    "file.png", "file.pns", "file.mng", "file.ppm", "file.pnm", "file.pgm",
    "file.pgmyuv", "file.pbm", "file.pam", "file.pfm", "file.phm", "file.cri",
    "file.pix", "file.dds", "file.mpg1-img", "file.mpg2-img", "file.mpg4-img",
    "file.y", "file.raw", "file.bmp", "file.tga", "file.tiff", "file.tif",
    "file.dng", "file.rw2", "file.sgi", "file.ptx", "file.pcd", "file.pcx",
    "file.pic", "file.pct", "file.pict", "file.sun", "file.ras", "file.rs",
    "file.im1", "file.im8", "file.im24", "file.im32", "file.sunras",
    "file.svg", "file.svgz", "file.j2c", "file.jp2", "file.jpc", "file.j2k",
    "file.dpx", "file.exr", "file.yuv10", "file.webp", "file.xbm", "file.xpm",
    "file.xface", "file.xwd", "file.img", "file.ximg", "file.timg", "file.vbn",
    "file.jxl", "file.jxs", "file.qoi", "file.hdr", "file.wbmp",
    /* case insensitivity */
    "file.JPEG", "file.Jpg", "file.PNG", "file.PnG", "file.pNg",
    "file.MPG1-IMG", "file.MpG2-ImG", "file.SUN", "file.WBMP", "file.QOI",
    "file.JPEGXL", "file.RADIANCE_HDR",
    /* structural edge cases */
    "file", "", ".", "..", ".png", "a.b.png", "a.png.b", "dir.d/file",
    "dir.d/file.png", "file.tar.gz", "file.pngx", "file.png.", "file..png",
    "file...png", "file.jpeg", "file.pic", "file.pict", "file.pct",
    "file.y", "file.raw", "file.dng", "file.mpo", "file.pns", "file.mng",
    "file.sun", "file.im1", "file.im8", "file.im24", "file.im32",
    "file.sunras", "file.rs", "file.ras",
    /* long names */
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.png",
    "file.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "file.pngaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    /* non-ASCII bytes in the extension (av_strcasecmp is byte-wise) */
    "file.\xffpng", "file.p\xffg", "file.\xc3\xa9", "file.PNG\xff",
    "file.\xff", "file.\x80", "file.png\x80", "\xff.png", "\x80.png",
    "file.\x7f", "file.\x01", "file.p\x01g",
    /* embedded dots / path-like */
    "a.b.c.d.png", "a.b.c.d.jpeg", "./file.png", "../file.png",
    "dir.with.dots/file.name.png", "file.name.with.dots",
    /* numeric / weird extensions */
    "file.0", "file.1", "file.00", "file.000", "file.123", "file.-1",
    "file.png.png", "file.jpg.jpg", "file.raw.raw",
    /* whitespace in extension */
    "file. png", "file.png ", "file.\tpng", "file.pn g",
    /* extension equal to a tag with different trailing content */
    "file.pn", "file.pm", "file.p", "file.j", "file.jp", "file.jp2x",
    "file.m", "file.mp", "file.mpg", "file.mpg1", "file.mpg1-", "file.mpg1-im",
    "file.mpg1-imgx", "file.sunra", "file.sunrasx", "file.x", "file.xi",
    "file.xim", "file.ximgx", "file.t", "file.ti", "file.tim", "file.timgx",
    /* the NONE terminator row must never match: empty extension */
    "file.", "file..", "file...",
    /* duplicate-extension precedence: first table row wins */
    "file.pic", "file.pict", "file.pct",
    /* high-byte lookalikes of ASCII */
    "file.\xe2\x98\x83", "file.\xc0\xae", "file.\xff\xfe",
    /* very long extension that could overflow a fixed buffer */
    "file.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "file.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "file.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "file.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "file.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    /* 11-char extension: fits char str[12] with NUL */
    "file.abcdefghijk",
    /* 12-char extension: does not fit */
    "file.abcdefghijkl",
    /* mixed case with non-ASCII */
    "file.\xffPNG", "file.P\xffNG", "file.\xc3\x89", "file.\xc3\xa9",
    /* bare extension only */
    "png", "jpeg", "raw", "y", "pic", "hdr", "wbmp", "jxl",
    /* leading/trailing dots */
    "...png", "png...", ".png.", "..png..",
    /* windows-style path */
    "C:\\dir\\file.png", "C:\\dir.d\\file", "file.png\\",
    /* percent / url-ish */
    "file%2Epng", "file.png%20", "file%2Epng%20",
    /* utf-8 name with ascii extension */
    "\xc3\xa9\xc3\xa9.png", "\xe2\x98\x83.jpg",
    /* empty-ish */
    ".", "..", "...", "....",
};

/* av_strcasecmp pairs; buffers may contain embedded NULs (C-string stop) */
struct sc_pair { const char *a; const char *b; size_t alen; size_t blen; };
static const struct sc_pair sc_pairs[] = {
    { "png",   "PNG",   3, 3 },
    { "PNG",   "png",   3, 3 },
    { "png",   "jpg",   3, 3 },
    { "jpg",   "png",   3, 3 },
    { "",      "",      0, 0 },
    { "",      "a",     0, 1 },
    { "a",     "",      1, 0 },
    { "a",     "A",     1, 1 },
    { "A",     "a",     1, 1 },
    { "ab",    "a",     2, 1 },
    { "a",     "ab",    1, 2 },
    { "abc",   "abd",   3, 3 },
    { "abd",   "abc",   3, 3 },
    { "Z",     "z",     1, 1 },
    { "z",     "Z",     1, 1 },
    { "[",     "{",     1, 1 },
    { "{",     "[",     1, 1 },
    { "\xff",  "\xff",  1, 1 },
    { "\xff",  "\xfe",  1, 1 },
    { "\xff",  "A",     1, 1 },
    { "\xc0",  "\xe0",  1, 1 },
    { "\x80",  "\x80",  1, 1 },
    { "\x80",  "A",     1, 1 },
    { "PNG",   "png",   3, 3 },
    { "PnG",   "pNg",   3, 3 },
    { "mpg1-img", "MPG1-IMG", 8, 8 },
    { "mpg1-img", "mpg1-imf", 8, 8 },
    { "mpg1-imf", "mpg1-img", 8, 8 },
    { "abcdefghijk", "ABCDEFGHIJK", 11, 11 },
    { "abcdefghijk", "abcdefghijkl", 11, 12 },
    { "abcdefghijkl", "abcdefghijk", 12, 11 },
    /* octal escapes: \x00b would be a single 0x0b byte (greedy hex escape) */
    { "a",     "a\000b", 1, 3 },   /* embedded NUL: b stops early */
    { "a\000b", "a",     3, 1 },
    { "a\000b", "a\000c", 3, 3 },  /* both stop at NUL: equal */
    { "a\000b", "ab",    3, 2 },   /* a stops at NUL, b does not */
    { "ab",    "a\000b", 2, 3 },
    { "\000",  "",       1, 0 },
    { "",      "\000",   0, 1 },
    { "A\000B", "a\000b", 3, 3 },
    { "a\000\xff", "a",     3, 1 },  /* NUL hides the high byte */
    { "a\000\xff", "a\000\xfe", 3, 3 },
    { "a\000\xff", "ab",    3, 2 },
    { "a\000\xff", "a\001", 3, 2 },
    { "PNG\000junk", "png", 8, 3 },  /* trailing garbage after NUL */
    { "png", "PNG\000junk", 3, 8 },
};

int main(void)
{
    const IdStrMap *p;
    size_t i;

    /* full table dump */
    for (p = ff_img_tags; p->id; p++)
        printf("TAG\t%d\t%s\n", p->id, p->str);
    printf("TERM\t%d\t%s\n", p->id, p->str);

    for (i = 0; i < sizeof(guess_names) / sizeof(guess_names[0]); i++) {
        const char *n = guess_names[i];
        printf("GUESS\t");
        hexdump((const unsigned char *)n, strlen(n));
        printf("\t%d\n", ff_guess_image2_codec(n));
    }

    for (i = 0; i < sizeof(sc_pairs) / sizeof(sc_pairs[0]); i++) {
        printf("SC\t");
        hexdump((const unsigned char *)sc_pairs[i].a, sc_pairs[i].alen);
        printf("\t");
        hexdump((const unsigned char *)sc_pairs[i].b, sc_pairs[i].blen);
        printf("\t%d\n", av_strcasecmp(sc_pairs[i].a, sc_pairs[i].b));
    }

    return 0;
}
