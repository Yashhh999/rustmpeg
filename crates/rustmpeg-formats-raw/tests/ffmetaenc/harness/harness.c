/* Oracle harness for libavformat/ffmetaenc.c (FFmpeg release/9.1).
 *
 * Compiles the verbatim ffmetaenc.c against minimal stub headers and drives
 * ff_ffmetadata_muxer.write_header / write_packet / write_trailer with
 * hand-built AVFormatContext state, dumping the exact output bytes plus the
 * three return codes for every scenario.  Deterministic: no time, no
 * randomness, no libc locale dependence.
 *
 * usage: ./harness <output-dir>
 */
#include <inttypes.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "avformat.h"
#include "libavutil/dict.h"

/* ------------------------------------------------------------------ */
/* AVIOContext backed by a growable memory buffer                      */
/* ------------------------------------------------------------------ */
typedef struct Buf {
    unsigned char *data;
    size_t len;
    size_t cap;
} Buf;

static void buf_reserve(Buf *b, size_t extra)
{
    if (b->len + extra > b->cap) {
        size_t nc = b->cap ? b->cap : 256;
        while (nc < b->len + extra)
            nc *= 2;
        b->data = realloc(b->data, nc);
        if (!b->data) {
            fprintf(stderr, "oom\n");
            exit(2);
        }
        b->cap = nc;
    }
}

void avio_write(AVIOContext *s, const unsigned char *buf, int size)
{
    Buf *b = s->opaque;
    buf_reserve(b, (size_t)size);
    memcpy(b->data + b->len, buf, (size_t)size);
    b->len += (size_t)size;
}

void avio_w8(AVIOContext *s, int c)
{
    unsigned char ch = (unsigned char)c;
    avio_write(s, &ch, 1);
}

void avio_printf(AVIOContext *s, const char *fmt, ...)
{
    char tmp[1024];
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0)
        avio_write(s, (const unsigned char *)tmp, (int)n);
}

/* ------------------------------------------------------------------ */
/* AVDictionary (real dict.c layout; entries built in insertion order) */
/* ------------------------------------------------------------------ */
const AVDictionaryEntry *av_dict_iterate(const AVDictionary *m,
                                         const AVDictionaryEntry *prev)
{
    ptrdiff_t i;
    if (!m || !m->elems)
        return NULL;
    if (!prev)
        return m->count > 0 ? &m->elems[0] : NULL;
    i = prev - m->elems;
    i++;
    return i < m->count ? &m->elems[i] : NULL;
}

static AVDictionary *dict_new(void)
{
    return calloc(1, sizeof(AVDictionary));
}

static void dict_add(AVDictionary *d, char *key, char *value)
{
    d->elems = realloc(d->elems, (size_t)(d->count + 1) * sizeof(*d->elems));
    if (!d->elems) {
        fprintf(stderr, "oom\n");
        exit(2);
    }
    d->elems[d->count].key = key;
    d->elems[d->count].value = value;
    d->count++;
}

/* ------------------------------------------------------------------ */
/* AVFormatContext builders                                            */
/* ------------------------------------------------------------------ */
static AVFormatContext *ctx_new(Buf *b)
{
    AVFormatContext *s = calloc(1, sizeof(*s));
    s->pb = calloc(1, sizeof(*s->pb));
    s->pb->opaque = b;
    return s;
}

static AVStream *ctx_add_stream(AVFormatContext *s)
{
    s->streams = realloc(s->streams,
                         (size_t)(s->nb_streams + 1) * sizeof(*s->streams));
    s->streams[s->nb_streams] = calloc(1, sizeof(**s->streams));
    return s->streams[s->nb_streams++];
}

static AVChapter *ctx_add_chapter(AVFormatContext *s)
{
    s->chapters = realloc(s->chapters,
                          (size_t)(s->nb_chapters + 1) * sizeof(*s->chapters));
    s->chapters[s->nb_chapters] = calloc(1, sizeof(**s->chapters));
    return s->chapters[s->nb_chapters++];
}

/* ------------------------------------------------------------------ */
/* Scenarios                                                           */
/* ------------------------------------------------------------------ */

/* 0: completely empty context. */
static void build_empty(AVFormatContext *s)
{
    (void)s;
}

/* 1: format metadata exercising every escapable character and friends. */
static void build_fmt_tags(AVFormatContext *s)
{
    s->metadata = dict_new();
    dict_add(s->metadata, "title", "Hello World");
    dict_add(s->metadata, "artist", "a#b;c=d\\e\nf");
    dict_add(s->metadata, "empty", "");
    dict_add(s->metadata, "", "v");
    dict_add(s->metadata, "utf8", "h\xc3\xa9llo\xe2\x80\x94w\xc3\xb6rld \xe2\x9c\x93");
    dict_add(s->metadata, "cr", "a\rb");
    dict_add(s->metadata, "tab", "a\tb");
    dict_add(s->metadata, "backslash", "\\\\");
    dict_add(s->metadata, "semi", ";");
    dict_add(s->metadata, "hash", "#");
    dict_add(s->metadata, "eq", "=");
    dict_add(s->metadata, "nl", "\n");
    dict_add(s->metadata, "spaces", "  leading and trailing  ");
}

/* 2: streams: no metadata / empty dictionary / populated dictionary. */
static void build_streams(AVFormatContext *s)
{
    AVStream *st;
    (void)ctx_add_stream(s); /* no metadata (NULL) */
    st = ctx_add_stream(s);
    st->metadata = dict_new(); /* empty dictionary */
    st = ctx_add_stream(s);
    st->metadata = dict_new();
    dict_add(st->metadata, "id", "1");
    dict_add(st->metadata, "language", "eng");
    dict_add(st->metadata, "title", "stream #3");
}

/* 3: chapters: time_base/start/end extremes and metadata. */
static void build_chapters(AVFormatContext *s)
{
    AVChapter *c;
    c = ctx_add_chapter(s);
    c->time_base = (AVRational){ 1, 1000 };
    c->start = 0;
    c->end = 500;
    c->metadata = dict_new();
    dict_add(c->metadata, "title", "Chapter 1");
    c = ctx_add_chapter(s);
    c->time_base = (AVRational){ 1, 1000000000 };
    c->start = -100;
    c->end = INT64_MAX;
    c = ctx_add_chapter(s);
    c->time_base = (AVRational){ -1, 2 };
    c->start = INT64_MIN;
    c->end = 0;
    c = ctx_add_chapter(s);
    c->time_base = (AVRational){ 0, 0 };
    c->start = 0;
    c->end = INT64_MIN; /* AV_NOPTS_VALUE */
    c->metadata = dict_new();
    dict_add(c->metadata, "a", "b");
    c = ctx_add_chapter(s);
    c->time_base = (AVRational){ 1001, 30000 };
    c->start = 123456789012345;
    c->end = -987654321098765;
    c->metadata = dict_new(); /* empty */
}

/* 4: everything at once (streams are written before chapters). */
static void build_all(AVFormatContext *s)
{
    AVStream *st;
    AVChapter *c;
    s->metadata = dict_new();
    dict_add(s->metadata, "title", "All");
    dict_add(s->metadata, "comment", "x#y;z=w\\v\nu");
    st = ctx_add_stream(s);
    st->metadata = dict_new();
    dict_add(st->metadata, "id", "0");
    (void)ctx_add_stream(s);
    c = ctx_add_chapter(s);
    c->time_base = (AVRational){ 1, 1000 };
    c->start = 0;
    c->end = 1000;
    c->metadata = dict_new();
    dict_add(c->metadata, "title", "C1");
    c = ctx_add_chapter(s);
    c->time_base = (AVRational){ 1001, 30000 };
    c->start = -5;
    c->end = 123456789;
}

/* 5: write_packet is called between header and trailer. */
static void build_packet(AVFormatContext *s)
{
    s->metadata = dict_new();
    dict_add(s->metadata, "title", "packet");
}

/* 6: embedded NUL bytes in keys/values (C strings stop at the NUL). */
static void build_nul(AVFormatContext *s)
{
    static char k_nul[] = { 'k', 0, 'y', 0 };
    static char v_nul[] = { 'a', 0, 'b', 0 };
    s->metadata = dict_new();
    dict_add(s->metadata, k_nul, "v");
    dict_add(s->metadata, "n", v_nul);
    dict_add(s->metadata, "after", "z");
}

/* 7: multi-byte UTF-8 (every byte >= 0x80 passes through unescaped). */
static void build_utf8(AVFormatContext *s)
{
    s->metadata = dict_new();
    dict_add(s->metadata, "\xf0\x9f\x98\x80", "emoji key");
    dict_add(s->metadata, "key", "\xc3\xa9\xe2\x82\xac\xe2\x80\xa8");
    dict_add(s->metadata, "\xc3\xa9", "\xc3\xa9");
}

/* ------------------------------------------------------------------ */
/* Runner                                                              */
/* ------------------------------------------------------------------ */
typedef struct Scenario {
    const char *name;
    void (*build)(AVFormatContext *s);
    int with_packet;
} Scenario;

static const Scenario scenarios[] = {
    { "empty",     build_empty,     0 },
    { "fmt_tags",  build_fmt_tags,  0 },
    { "streams",   build_streams,   0 },
    { "chapters",  build_chapters,  0 },
    { "all",       build_all,       0 },
    { "packet",    build_packet,    1 },
    { "nul",       build_nul,       0 },
    { "utf8",      build_utf8,      0 },
};

int main(int argc, char **argv)
{
    const char *outdir = argc > 1 ? argv[1] : ".";
    char path[4096];
    size_t i;
    FILE *rc;

    snprintf(path, sizeof(path), "%s/retcodes.txt", outdir);
    rc = fopen(path, "w");
    if (!rc) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }

    for (i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++) {
        const Scenario *sc = &scenarios[i];
        Buf b = { 0 };
        AVFormatContext *s = ctx_new(&b);
        AVPacket pkt = { 0 };
        int rh, rp = 0, rt;

        sc->build(s);
        rh = ff_ffmetadata_muxer.write_header(s);
        if (sc->with_packet)
            rp = ff_ffmetadata_muxer.write_packet(s, &pkt);
        rt = ff_ffmetadata_muxer.write_trailer(s);

        snprintf(path, sizeof(path), "%s/%s.ffmeta", outdir, sc->name);
        {
            FILE *f = fopen(path, "wb");
            if (!f) {
                fprintf(stderr, "cannot open %s\n", path);
                return 2;
            }
            if (b.len)
                fwrite(b.data, 1, b.len, f);
            fclose(f);
        }
        fprintf(rc, "%s %d %d %d %zu\n", sc->name, rh, rp, rt, b.len);
        printf("%s: header=%d packet=%d trailer=%d bytes=%zu\n",
               sc->name, rh, rp, rt, b.len);

        free(b.data);
        free(s->pb);
        free(s);
    }
    fclose(rc);
    return 0;
}
