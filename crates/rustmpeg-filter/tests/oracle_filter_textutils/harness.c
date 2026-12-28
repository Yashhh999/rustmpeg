/*
 * Oracle harness for libavfilter/textutils.c (FFmpeg release/9.1).
 *
 * The verbatim upstream textutils.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/textutils.c)
 * is #included here (so the file-scope static functions
 * ff_expand_text_function_internal() / ff_expand_text_function() are visible)
 * and compiled against the FFmpeg 9.1 static libavutil installed in
 * /home/vscode/ffmpeg9-inst.
 *
 * Build (from this directory; the binary is kept out of the source tree):
 *   mkdir -p /tmp/opencode/textutils
 *   gcc -O2 -fwrapv -Wall -Wextra \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9-inst/include -I. \
 *       -o /tmp/opencode/textutils/harness harness.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lz -latomic -pthread \
 *       -Wl,--wrap=av_gettime
 *
 * Run and regenerate the fixture (the fixture is the hex of the text):
 *   TZ=UTC /tmp/opencode/textutils/harness > /tmp/opencode/textutils/oracle.txt
 *   python3 -c 'import sys; sys.stdout.write(open("/tmp/opencode/textutils/oracle.txt","rb").read().hex()+"\n")' \
 *       > ../fixtures/oracle_filter_textutils.hex
 *
 * av_gettime() is wrapped with a per-case constant so ff_print_time() is
 * deterministic; TZ=UTC makes localtime_r() == gmtime_r() so the Rust port
 * (which has no timezone database) can match both.
 *
 * Output format (one case per three lines):
 *   CASE <kind> <name>
 *   IN <hex of the exact bytes the Rust side reconstructs as input>
 *   OUT <hex of the exact bytes the Rust side must produce>
 *
 * All multi-byte integers and f64 are native (little-endian x86-64).
 *
 * Kinds and wire formats:
 *   expand          in: u32 size_max, u32 text_len, text bytes
 *                   out: i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes
 *                   (size_max 0 = COUNT_ONLY, 1 = AUTOMATIC, 0xffffffff =
 *                    UNLIMITED, else the exact AVBPrint size_max)
 *   expand_null     in: u32 size_max
 *                   out: i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes
 *   expand_func     in: u32 start_pos, u32 text_len, text bytes, u32 size_max
 *                   out: i32 ret, u32 new_pos, u32 bp_len, u32 bp_size,
 *                        u32 nbytes, bytes
 *   print_pts       in: f64 pts, u8 has_delta, optstr delta, str fmt,
 *                   optstr strftime_fmt
 *                   out: i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes
 *   print_time      in: i64 fake_unow, u8 localtime, optstr strftime_fmt
 *                   out: i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes
 *   print_eval_expr in: u32 expr_len, expr bytes, f64 x, f64 y, f64 z
 *                   out: i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes
 *   print_fmt_expr  in: u32 expr_len, expr bytes, f64 x, f64 y, f64 z,
 *                   u8 format, i32 positions
 *                   out: i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes
 *   load_textfile   in: u32 mode, u32 content_len, content bytes
 *                   out: i32 ret, u32 has_size, u32 text_size,
 *                        u32 text_len, text bytes
 *   is_newline      in: u32 c
 *                   out: i32 result
 *
 * "optstr" is u8 present, then a length-prefixed string.  The expansion
 * function table and the eval function/variable tables are fixed and are
 * mirrored verbatim in the Rust test.
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <fenv.h>
#include <unistd.h>

#include "textutils.c"

/* ------------------------------------------------------------------ output */

typedef struct { uint8_t *p; size_t len, cap; } Buf;

static void buf_init(Buf *b) { b->p = NULL; b->len = b->cap = 0; }
static void buf_free(Buf *b) { free(b->p); b->p = NULL; b->len = b->cap = 0; }

static void buf_reserve(Buf *b, size_t n)
{
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 64;
        while (cap < b->len + n) cap *= 2;
        b->p = realloc(b->p, cap);
        if (!b->p) { fprintf(stderr, "OOM\n"); exit(1); }
        b->cap = cap;
    }
}

static void buf_u8(Buf *b, uint8_t v) { buf_reserve(b, 1); b->p[b->len++] = v; }
static void buf_u32(Buf *b, uint32_t v) { buf_reserve(b, 4); memcpy(b->p + b->len, &v, 4); b->len += 4; }
static void buf_i32(Buf *b, int32_t v) { buf_u32(b, (uint32_t)v); }
static void buf_u64(Buf *b, uint64_t v) { buf_reserve(b, 8); memcpy(b->p + b->len, &v, 8); b->len += 8; }
static void buf_i64(Buf *b, int64_t v) { buf_u64(b, (uint64_t)v); }
static void buf_f64(Buf *b, double v) { buf_reserve(b, 8); memcpy(b->p + b->len, &v, 8); b->len += 8; }
static void buf_bytes(Buf *b, const void *p, size_t n) { if (n) { buf_reserve(b, n); memcpy(b->p + b->len, p, n); b->len += n; } }
static void buf_str(Buf *b, const char *s) { size_t n = strlen(s); buf_u32(b, (uint32_t)n); buf_bytes(b, s, n); }
static void buf_optstr(Buf *b, const char *s) { if (s) { buf_u8(b, 1); buf_str(b, s); } else buf_u8(b, 0); }

static void emit(const char *kind, const char *name, const Buf *in, const Buf *out)
{
    printf("CASE %s %s\nIN ", kind, name);
    for (size_t i = 0; i < in->len; i++) printf("%02x", in->p[i]);
    printf("\nOUT ");
    for (size_t i = 0; i < out->len; i++) printf("%02x", out->p[i]);
    printf("\n");
}

/* bp.len / bp.size / the bytes as_bytes() exposes (min(len, size-1)). */
static void buf_bprint(Buf *b, const AVBPrint *bp)
{
    size_t n = bp->len < bp->size ? bp->len : (bp->size ? bp->size - 1 : 0);
    buf_u32(b, bp->len);
    buf_u32(b, bp->size);
    buf_u32(b, (uint32_t)n);
    buf_bytes(b, bp->str, n);
}

/* ------------------------------------------------------------- expand table */

static int fn_echo(void *ctx, AVBPrint *bp, const char *name, unsigned argc, char **argv)
{
    (void)ctx; (void)name;
    if (argc >= 1) av_bprintf(bp, "%s", argv[0]);
    return 0;
}

static int fn_concat(void *ctx, AVBPrint *bp, const char *name, unsigned argc, char **argv)
{
    (void)ctx; (void)name;
    for (unsigned i = 0; i < argc; i++) {
        if (i) av_bprintf(bp, "|");
        av_bprintf(bp, "%s", argv[i]);
    }
    return 0;
}

static int fn_upper(void *ctx, AVBPrint *bp, const char *name, unsigned argc, char **argv)
{
    (void)ctx; (void)name;
    if (argc >= 1) {
        for (const unsigned char *p = (const unsigned char *)argv[0]; *p; p++)
            av_bprint_chars(bp, av_toupper(*p), 1);
    }
    return 0;
}

static int fn_const(void *ctx, AVBPrint *bp, const char *name, unsigned argc, char **argv)
{
    (void)ctx; (void)name; (void)argc; (void)argv;
    av_bprintf(bp, "CONST");
    return 0;
}

static int fn_fail(void *ctx, AVBPrint *bp, const char *name, unsigned argc, char **argv)
{
    (void)ctx; (void)name; (void)argc; (void)argv;
    av_bprintf(bp, "PARTIAL");
    return -5;
}

static int fn_many(void *ctx, AVBPrint *bp, const char *name, unsigned argc, char **argv)
{
    (void)ctx; (void)name; (void)argv;
    av_bprintf(bp, "%u", argc);
    return 0;
}

static int fn_empty(void *ctx, AVBPrint *bp, const char *name, unsigned argc, char **argv)
{
    (void)ctx; (void)bp; (void)name; (void)argc; (void)argv;
    return 0;
}

static const FFExpandTextFunction functions[] = {
    { "echo",   1, 1,   fn_echo },
    { "concat", 0, 16,  fn_concat },
    { "upper",  1, 1,   fn_upper },
    { "const",  0, 0,   fn_const },
    { "fail",   0, 0,   fn_fail },
    { "many",   0, 100, fn_many },
    { "empty",  0, 0,   fn_empty },
};

static FFExpandTextContext expand_ctx = {
    NULL, functions, sizeof(functions) / sizeof(functions[0]),
};

/* --------------------------------------------------------------- eval table */

typedef struct { double base; } EvalCtx;

static double fun_add2(void *opaque, double a, double b) { (void)opaque; return a + b; }
static double fun_mul2(void *opaque, double a, double b) { (void)opaque; return a * b; }
static double fun_ctxadd(void *opaque, double a, double b) { EvalCtx *c = opaque; return a + b + c->base; }
static double fun_bad(void *opaque, double a, double b) { (void)opaque; (void)a; (void)b; return NAN; }

static const char *const var_names[] = { "x", "y", "z", NULL };
static double var_values[3] = { 0, 0, 0 };
static const char *const fun_names[] = { "add2", "mul2", "ctxadd", "bad", NULL };
static ff_eval_func2 fun_values[] = { fun_add2, fun_mul2, fun_ctxadd, fun_bad };

/* ------------------------------------------------------------------- cases */

static void case_expand(const char *name, uint32_t size_max,
                        const uint8_t *text, size_t text_len)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_u32(&in, size_max);
    buf_u32(&in, (uint32_t)text_len);
    buf_bytes(&in, text, text_len);

    char *nul = malloc(text_len + 1);
    if (!nul) { fprintf(stderr, "OOM\n"); exit(1); }
    if (text_len) memcpy(nul, text, text_len);
    nul[text_len] = 0;

    AVBPrint bp;
    av_bprint_init(&bp, 0, size_max);
    int ret = ff_expand_text(&expand_ctx, nul, &bp);
    buf_i32(&out, ret);
    buf_bprint(&out, &bp);
    av_bprint_finalize(&bp, NULL);
    free(nul);
    emit("expand", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static void case_expand_null(const char *name, uint32_t size_max)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_u32(&in, size_max);

    AVBPrint bp;
    av_bprint_init(&bp, 0, size_max);
    int ret = ff_expand_text(&expand_ctx, NULL, &bp);
    buf_i32(&out, ret);
    buf_bprint(&out, &bp);
    av_bprint_finalize(&bp, NULL);
    emit("expand_null", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static void case_expand_func(const char *name, uint32_t start_pos,
                             const uint8_t *text, size_t text_len, uint32_t size_max)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_u32(&in, start_pos);
    buf_u32(&in, (uint32_t)text_len);
    buf_bytes(&in, text, text_len);
    buf_u32(&in, size_max);

    char *nul = malloc(text_len + 1);
    if (!nul) { fprintf(stderr, "OOM\n"); exit(1); }
    if (text_len) memcpy(nul, text, text_len);
    nul[text_len] = 0;

    AVBPrint bp;
    av_bprint_init(&bp, 0, size_max);
    const char *rtext = nul + start_pos;
    int ret = ff_expand_text_function((FFExpandTextContext *)&expand_ctx, &bp, &rtext);
    buf_i32(&out, ret);
    buf_u32(&out, (uint32_t)(rtext - nul));
    buf_bprint(&out, &bp);
    av_bprint_finalize(&bp, NULL);
    free(nul);
    emit("expand_func", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static void case_print_pts(const char *name, double pts, int has_delta,
                           const char *delta, const char *fmt,
                           const char *strftime_fmt)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_f64(&in, pts);
    buf_u8(&in, (uint8_t)has_delta);
    buf_optstr(&in, has_delta ? delta : NULL);
    buf_str(&in, fmt);
    buf_optstr(&in, strftime_fmt);

    AVBPrint bp;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    int ret = ff_print_pts(NULL, &bp, pts, has_delta ? delta : NULL, fmt, strftime_fmt);
    buf_i32(&out, ret);
    buf_bprint(&out, &bp);
    av_bprint_finalize(&bp, NULL);
    emit("print_pts", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static int64_t fake_unow;

int64_t __wrap_av_gettime(void) { return fake_unow; }

static void case_print_time(const char *name, int64_t unow, int localtime,
                            const char *strftime_fmt)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_i64(&in, unow);
    buf_u8(&in, (uint8_t)localtime);
    buf_optstr(&in, strftime_fmt);

    fake_unow = unow;
    AVBPrint bp;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    int ret = ff_print_time(NULL, &bp, strftime_fmt, (char)localtime);
    buf_i32(&out, ret);
    buf_bprint(&out, &bp);
    av_bprint_finalize(&bp, NULL);
    emit("print_time", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static void case_print_eval_expr(const char *name, const char *expr,
                                 double x, double y, double z)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_str(&in, expr);
    buf_f64(&in, x);
    buf_f64(&in, y);
    buf_f64(&in, z);

    var_values[0] = x; var_values[1] = y; var_values[2] = z;
    EvalCtx eval_ctx = { 100.0 };
    AVBPrint bp;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    int ret = ff_print_eval_expr(NULL, &bp, expr, fun_names, fun_values,
                                 var_names, var_values, &eval_ctx);
    buf_i32(&out, ret);
    buf_bprint(&out, &bp);
    av_bprint_finalize(&bp, NULL);
    emit("print_eval_expr", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static void case_print_fmt_expr(const char *name, const char *expr,
                                double x, double y, double z,
                                char format, int positions)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_str(&in, expr);
    buf_f64(&in, x);
    buf_f64(&in, y);
    buf_f64(&in, z);
    buf_u8(&in, (uint8_t)format);
    buf_i32(&in, positions);

    var_values[0] = x; var_values[1] = y; var_values[2] = z;
    EvalCtx eval_ctx = { 100.0 };
    AVBPrint bp;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    int ret = ff_print_formatted_eval_expr(NULL, &bp, expr, fun_names, fun_values,
                                           var_names, var_values, &eval_ctx,
                                           format, positions);
    buf_i32(&out, ret);
    buf_bprint(&out, &bp);
    av_bprint_finalize(&bp, NULL);
    emit("print_fmt_expr", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static void case_load_textfile(const char *name, uint32_t mode,
                               const uint8_t *content, size_t content_len)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_u32(&in, mode);
    buf_u32(&in, (uint32_t)content_len);
    buf_bytes(&in, content, content_len);

    const char *path = "/tmp/opencode/textutils_oracle_tmp.txt";
    const char *missing = "/tmp/opencode/textutils_oracle_nonexistent.txt";
    if (mode == 5) {
        unlink(missing);
        path = missing;
    } else {
        FILE *f = fopen(path, "wb");
        if (!f) { perror("fopen"); exit(1); }
        if (content_len) fwrite(content, 1, content_len, f);
        if (mode == 1 || mode == 7 || mode == 8 || mode == 10) fputc('\n', f);
        if (mode == 2) fputc('\r', f);
        if (mode == 3) fputc('\f', f);
        if (mode == 4) fputc('\v', f);
        if (mode == 8) fputc('\n', f);
        if (mode == 9) fputc('\r', f);
        fclose(f);
    }

    unsigned char *text = NULL;
    size_t text_size = 0;
    size_t *text_size_p = (mode == 7) ? NULL : &text_size;
    int ret = ff_load_textfile(NULL, path, &text, text_size_p);
    buf_i32(&out, ret);
    buf_u32(&out, text_size_p ? 1 : 0);
    buf_u32(&out, (uint32_t)text_size);
    if (ret == 0) {
        buf_u32(&out, (uint32_t)text_size);
        buf_bytes(&out, text, text_size);
    } else {
        buf_u32(&out, 0);
    }
    av_free(text);
    emit("load_textfile", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

static void case_is_newline(const char *name, uint32_t c)
{
    Buf in, out;
    buf_init(&in); buf_init(&out);
    buf_u32(&in, c);
    buf_i32(&out, ff_is_newline(c));
    emit("is_newline", name, &in, &out);
    buf_free(&in); buf_free(&out);
}

/* -------------------------------------------------------------------- main */

#define EXPAND(n, t) case_expand(n, 0xffffffffu, (const uint8_t *)(t), strlen(t))
#define EXPAND_SM(n, sm, t) case_expand(n, sm, (const uint8_t *)(t), strlen(t))

int main(void)
{
    /* Make localtime_r() == gmtime_r() for the localtime cases. */
    setenv("TZ", "UTC", 1);
    tzset();

    /* ---------------------------------------------------------- expand */
    EXPAND("empty", "");
    EXPAND("plain", "hello world");
    EXPAND("backslash_n", "a\\nb");
    EXPAND("backslash_t", "a\\tb");
    EXPAND("backslash_backslash", "a\\\\b");
    EXPAND("backslash_end", "abc\\");
    EXPAND("backslash_percent", "\\%{echo:hi}");
    EXPAND("backslash_brace", "\\{echo:hi}");
    EXPAND("percent_plain", "abc%def");
    EXPAND("percent_end", "abc%");
    EXPAND("percent_brace", "%{echo:hi}");
    EXPAND("percent_brace_end", "abc%{echo:hi}");
    EXPAND("percent_brace_mid", "abc%{echo:hi}def");
    EXPAND("percent_brace_two", "%{echo:a}%{echo:b}");
    EXPAND("nested", "%{echo:%{const}}");
    EXPAND("echo", "%{echo:hello}");
    EXPAND("echo_empty_arg", "%{echo:}");
    EXPAND("echo_no_arg", "%{echo}");
    EXPAND("echo_two_args", "%{echo:a:b}");
    EXPAND("echo_three_args", "%{echo:a:b:c}");
    EXPAND("echo_space_arg", "%{echo: hello }");
    EXPAND("echo_quoted", "%{echo:'a:b'}");
    EXPAND("echo_quoted_space", "%{echo:' a '}");
    EXPAND("echo_escaped_colon", "%{echo:a\\:b}");
    EXPAND("echo_escaped_brace", "%{echo:a\\}b}");
    EXPAND("echo_escaped_backslash", "%{echo:a\\\\b}");
    EXPAND("concat", "%{concat:a:b:c}");
    EXPAND("concat_empty", "%{concat}");
    EXPAND("concat_empty_args", "%{concat::}");
    EXPAND("concat_one", "%{concat:a}");
    EXPAND("upper", "%{upper:abc}");
    EXPAND("upper_nonalpha", "%{upper:a1b!}");
    EXPAND("upper_empty", "%{upper:}");
    EXPAND("const", "%{const}");
    EXPAND("const_arg", "%{const:x}");
    EXPAND("fail", "%{fail}");
    EXPAND("fail_after", "pre%{fail}post");
    EXPAND("many", "%{many:a:b:c}");
    EXPAND("many_0", "%{many}");
    EXPAND("many_15", "%{many:1:2:3:4:5:6:7:8:9:10:11:12:13:14:15}");
    EXPAND("many_16", "%{many:1:2:3:4:5:6:7:8:9:10:11:12:13:14:15:16}");
    EXPAND("many_17", "%{many:1:2:3:4:5:6:7:8:9:10:11:12:13:14:15:16:17}");
    EXPAND("many_20", "%{many:1:2:3:4:5:6:7:8:9:10:11:12:13:14:15:16:17:18:19:20}");
    EXPAND("unknown", "%{unknown:x}");
    EXPAND("unknown_empty", "%{}");
    EXPAND("stray_brace", "abc{}def");
    EXPAND("unterminated", "%{echo:hi");
    EXPAND("unterminated2", "%{echo:hi:");
    EXPAND("unterminated3", "%{");
    EXPAND("unterminated4", "%");
    EXPAND("newline", "a\nb");
    EXPAND("tab", "a\tb");
    EXPAND("nul_mid", "abc\0def");
    {
        static const uint8_t nul_text[] = { 'a', 'b', 'c', 0, 'd', 'e', 'f' };
        case_expand("nul_mid2", 0xffffffffu, nul_text, sizeof(nul_text));
        static const uint8_t nul_first[] = { 0, 'a', 'b', 'c' };
        case_expand("nul_first", 0xffffffffu, nul_first, sizeof(nul_first));
    }
    EXPAND("utf8", "h\xc3\xa9llo w\xc3\xb6rld");
    {
        /* > AV_BPRINT_AUTOMATIC_SIZE (1004): exercises av_bprint growth. */
        static char long_text[5001];
        memset(long_text, 'x', 5000);
        long_text[5000] = 0;
        case_expand("long_text", 0xffffffffu, (const uint8_t *)long_text, 5000);
        static char long_expand[5001];
        for (int i = 0; i < 500; i++) memcpy(long_expand + i * 10, "%{echo:ab}", 10);
        long_expand[5000] = 0;
        case_expand("long_expand", 0xffffffffu, (const uint8_t *)long_expand, 5000);
    }
    EXPAND("percent_percent", "%%{echo:hi}");
    EXPAND("empty_braces", "%{}");
    EXPAND("colon_only", "%{:}");
    EXPAND("colon_colon", "%{::}");
    EXPAND("echo_colon", "%{echo::}");
    EXPAND_SM("trunc_8", 8, "hello world");
    EXPAND_SM("trunc_16", 16, "hello world");
    EXPAND_SM("trunc_1", 1, "hello");
    EXPAND_SM("trunc_0", 0, "hello");
    EXPAND_SM("trunc_2", 2, "hello");
    EXPAND_SM("trunc_32", 32, "hello world");
    case_expand_null("null", 0xffffffffu);
    case_expand_null("null_trunc", 8);

    /* ------------------------------------------------------ expand_func */
    case_expand_func("func_plain", 0, (const uint8_t *)"abc", 3, 0xffffffffu);
    case_expand_func("func_brace", 0, (const uint8_t *)"{echo:hi}", 9, 0xffffffffu);
    case_expand_func("func_brace_rest", 0, (const uint8_t *)"{echo:hi}rest", 13, 0xffffffffu);
    case_expand_func("func_mid", 3, (const uint8_t *)"abc{echo:hi}def", 15, 0xffffffffu);
    case_expand_func("func_open", 0, (const uint8_t *)"{", 1, 0xffffffffu);
    case_expand_func("func_empty", 0, (const uint8_t *)"{}", 2, 0xffffffffu);
    case_expand_func("func_echo", 0, (const uint8_t *)"{echo}", 6, 0xffffffffu);
    case_expand_func("func_echo_arg", 0, (const uint8_t *)"{echo:a:b}", 10, 0xffffffffu);
    case_expand_func("func_unknown", 0, (const uint8_t *)"{unknown}", 9, 0xffffffffu);
    case_expand_func("func_unterminated", 0, (const uint8_t *)"{echo:hi", 8, 0xffffffffu);
    case_expand_func("func_stray", 0, (const uint8_t *)"x{echo:hi}", 10, 0xffffffffu);
    case_expand_func("func_at_end", 10, (const uint8_t *)"abc{echo:hi}", 12, 0xffffffffu);
    case_expand_func("func_trunc", 0, (const uint8_t *)"{echo:hi}", 9, 8);

    /* -------------------------------------------------------- print_pts */
    static const double flt_vals[] = {
        0.0, -0.0, 1.0, -1.0, 1.5, -1.5, 0.0000005, 0.0000004,
        123456789.123456, -123456789.123456, 1e-7, 1e10, 1e300, -1e300,
        NAN, INFINITY, -INFINITY, 1.2345678901234567, 9007199254740993.0,
        0.1 + 0.2, 1.0 / 3.0, 2.0 / 3.0, 1e-300, 4.9e-324,
    };
    for (size_t i = 0; i < sizeof(flt_vals) / sizeof(flt_vals[0]); i++) {
        char name[64];
        snprintf(name, sizeof(name), "flt_%zu", i);
        case_print_pts(name, flt_vals[i], 0, NULL, "flt", NULL);
    }
    static const double hms_vals[] = {
        0.0, -0.0, 1.0, -1.0, 1.5, -1.5, 3599.9999, 3600.0, 3661.234,
        -3661.234, 86399.9999, 86400.0, 90061.0, -90061.0, NAN, INFINITY,
        -INFINITY, 1e15, 1e18, -1e18, 9223372036854.775, 9223372036854.776,
        -9223372036854.775, -9223372036854.776, 0.0005, -0.0005, 0.0015,
        59.9999, 60.0, 360000.0, 86400000.0, 1e12, -1e12,
    };
    for (size_t i = 0; i < sizeof(hms_vals) / sizeof(hms_vals[0]); i++) {
        char name[64];
        snprintf(name, sizeof(name), "hms_%zu", i);
        case_print_pts(name, hms_vals[i], 0, NULL, "hms", NULL);
        snprintf(name, sizeof(name), "hms24hh_%zu", i);
        case_print_pts(name, hms_vals[i], 0, NULL, "hms24hh", NULL);
    }
    /* NB: NaN/Inf are deliberately absent: (time_t)NaN is i64::MIN, for
       which glibc gmtime_r() returns NULL leaving struct tm partially
       uninitialized (UB), so no deterministic transcript exists. */
    static const double tm_vals[] = {
        0.0, 1.0, -1.0, 1234567890.123456, 999999999999.0, -999999999999.0,
        2147483647.0, -2147483648.0, 1e12, -1e12,
        86400.0, 31536000.0, -31536000.0,
    };
    static const char *const tm_fmts[] = {
        NULL, "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%a %b %e %H:%M:%S %Y",
        "%Y/%m/%d %H:%M:%S", "%%Y", "%F %T", "%Y-%m-%d %H:%M:%S.%N",
    };
    for (size_t i = 0; i < sizeof(tm_vals) / sizeof(tm_vals[0]); i++) {
        for (size_t j = 0; j < sizeof(tm_fmts) / sizeof(tm_fmts[0]); j++) {
            char name[64];
            snprintf(name, sizeof(name), "gmtime_%zu_%zu", i, j);
            case_print_pts(name, tm_vals[i], 0, NULL, "gmtime", tm_fmts[j]);
            snprintf(name, sizeof(name), "localtime_%zu_%zu", i, j);
            case_print_pts(name, tm_vals[i], 0, NULL, "localtime", tm_fmts[j]);
        }
    }
    case_print_pts("bad_fmt", 0.0, 0, NULL, "bad", NULL);
    case_print_pts("bad_fmt2", 1.0, 0, NULL, "", NULL);
    case_print_pts("bad_fmt3", 1.0, 0, NULL, "FLT", NULL);
    static const char *const deltas[] = {
        "1.5", "-2", "0", "0.000001", "bad", "", "1:2:3", "1e3", "-1:2:3.5",
        "now", "1s", "2h", "3m", "1.5s", " 1.5", "1.5 ", "+1.5", "1:2",
        "1:2:3:4", "999999999999999999999", "-0", "0.5", "1.999999",
    };
    for (size_t i = 0; i < sizeof(deltas) / sizeof(deltas[0]); i++) {
        char name[64];
        snprintf(name, sizeof(name), "delta_%zu", i);
        case_print_pts(name, 100.0, 1, deltas[i], "flt", NULL);
        snprintf(name, sizeof(name), "delta_hms_%zu", i);
        case_print_pts(name, 100.0, 1, deltas[i], "hms", NULL);
    }
    case_print_pts("delta_null", 100.0, 0, NULL, "flt", NULL);

    /* ------------------------------------------------------- print_time */
    static const int64_t unows[] = {
        0, 1, 999999, 1000000, 1234567890123456LL, 1234567890246456LL,
        -1, -1000000, -999999, 1234567890123456789LL, 1000000000000000LL,
        1583031355123456LL,
    };
    static const char *const time_fmts[] = {
        NULL, "", "%Y-%m-%d %H:%M:%S", "%S.%N", "%S.%3N", "%S.%1N",
        "%S.%6N", "%S.%0N", "%S.%7N", "%S.%12N", "%S.%99N", "%%N", "%N",
        "%Y-%m-%d %H:%M:%S.%N", "%", "%%", "abc", "%SN", "%S%N",
        "%S.%N%N", "%S.%2N%3N", "no percent", "%Y%%%N", "%Y%%N", "%1N",
        "%12N", "%0N", "%6N", "%000001N", "%123N", "%S.%Nx", "x%N",
        "%S.%N%%", "%S.%%N", "%S.%1N%1N",
    };
    for (size_t i = 0; i < sizeof(unows) / sizeof(unows[0]); i++) {
        for (size_t j = 0; j < sizeof(time_fmts) / sizeof(time_fmts[0]); j++) {
            for (int lt = 0; lt < 2; lt++) {
                char name[64];
                snprintf(name, sizeof(name), "time_%zu_%zu_%d", i, j, lt);
                case_print_time(name, unows[i], lt, time_fmts[j]);
            }
        }
    }

    /* -------------------------------------------------- print_eval_expr */
    static const char *const exprs[] = {
        "x+y", "x-y", "x*y", "x/y", "x^y", "add2(x,y)", "mul2(x,y)",
        "ctxadd(x,y)", "bad(1,2)", "sqrt(x)", "sin(x)", "1/0", "0/0",
        "-1/0", "1e308*10", "x", "1+2*3", "(1+2)*3", "x+y+z",
        "add2(add2(x,y),z)", "invalid", "", "x+", "+", "1..2", "print(1)",
        "random()", "eq(x,y)", "between(x,1,2)",
        "clip(x,1,2)", "ld(x,1)", "st(x,1)", "x;y", "x", "y", "z",
        "add2(x,1)", "mul2(2,3)", "ctxadd(1,2)", "bad(x,y)", "sqrt(-1)",
        "abs(x)", "floor(x)", "ceil(x)", "trunc(x)", "round(x)", "not(x)",
        "pow(x,2)", "hypot(x,y)", "if(x,1,2)", "ifnot(x,1,2)",
        /* gcd/bitand/bitor are absent: they convert double->int64, where
           the eval.c port deliberately saturates while C cvttsd2si
           returns i64::MIN (documented UB deviation). */
        "atan2(x,y)", "lerp(x,y,0.5)",
        "sgn(x)", "max(x,y)", "min(x,y)", "gte(x,y)", "gt(x,y)",
        "lte(x,y)", "lt(x,y)", "isnan(x)", "isinf(x)", "squish(x)",
        "gauss(x)", "taylor(x,3)", "root(x,2)", "mod(x,y)", "x%2",
        "x&&y", "x||y", "!x", "~x", "x?y:z",
    };
    static const double xyz[][3] = {
        { 0, 0, 0 }, { 1, 2, 3 }, { -1, -2, -3 }, { 2.5, -2.5, 0.5 },
        { 1e308, -1e308, 1e-308 }, { NAN, 1, 2 }, { INFINITY, 1, 2 },
        { -INFINITY, 1, 2 }, { 3.14159, 2.71828, 1.41421 },
    };
    for (size_t i = 0; i < sizeof(exprs) / sizeof(exprs[0]); i++) {
        for (size_t j = 0; j < sizeof(xyz) / sizeof(xyz[0]); j++) {
            char name[64];
            snprintf(name, sizeof(name), "eval_%zu_%zu", i, j);
            case_print_eval_expr(name, exprs[i], xyz[j][0], xyz[j][1], xyz[j][2]);
        }
    }

    /* -------------------------------------------------- print_fmt_expr */
    static const char *const fexprs[] = {
        "0", "42", "-42", "255", "2147483647", "2147483648", "-2147483648",
        "-2147483649", "1e9", "3.99", "-3.99", "0.5", "-0.5", "1/0", "-1/0",
        "0/0", "x", "x+y", "1e18", "-1e18", "2147483647.9", "-2147483648.5",
        "-2147483649.0", "0.9999999", "-0.9999999", "1e-10", "NAN", "INFINITY",
    };
    static const char formats[] = { 'x', 'X', 'd', 'u', 'f', 'i', 'c', ' ' };
    static const int positions[] = { -1, 0, 1, 3, 8, 20 };
    for (size_t i = 0; i < sizeof(fexprs) / sizeof(fexprs[0]); i++) {
        for (size_t j = 0; j < sizeof(formats) / sizeof(formats[0]); j++) {
            for (size_t k = 0; k < sizeof(positions) / sizeof(positions[0]); k++) {
                char name[64];
                snprintf(name, sizeof(name), "fmt_%zu_%zu_%zu", i, j, k);
                case_print_fmt_expr(name, fexprs[i], 1, 2, 3, formats[j], positions[k]);
            }
        }
    }
    /* a few with variable expressions */
    case_print_fmt_expr("fmt_var1", "x", 42, 0, 0, 'd', 5);
    case_print_fmt_expr("fmt_var2", "x+y", 42, 8, 0, 'x', 4);
    case_print_fmt_expr("fmt_var3", "x*y", 3, 5, 0, 'X', 8);
    case_print_fmt_expr("fmt_var4", "x-y", 3, 5, 0, 'u', 8);

    /* ---------------------------------------------------- load_textfile */
    static const char *const contents[] = {
        "", "hello", "hello\n", "hello\r", "hello\f", "hello\v",
        "hello\n\n", "hello\r\n", "hello\nworld\n", "hello\nworld",
        "a", "\n", "\r", "\n\n", "  spaced  \n", "utf8 h\xc3\xa9llo\n",
        "no newline", "trailing spaces   ", "\t\n",
    };
    for (size_t i = 0; i < sizeof(contents) / sizeof(contents[0]); i++) {
        for (uint32_t mode = 0; mode <= 10; mode++) {
            char name[64];
            snprintf(name, sizeof(name), "load_%zu_%u", i, mode);
            case_load_textfile(name, mode, (const uint8_t *)contents[i], strlen(contents[i]));
        }
    }

    /* ------------------------------------------------------- is_newline */
    static const uint32_t nls[] = {
        0, '\n', '\r', '\f', '\v', ' ', 'x', 0x100, 0xffffffff, 0x0a000000,
        0x0d000000, 0x0c000000, 0x0b000000, 0x0a, 0x0d, 0x0c, 0x0b,
    };
    for (size_t i = 0; i < sizeof(nls) / sizeof(nls[0]); i++) {
        char name[64];
        snprintf(name, sizeof(name), "nl_%zu", i);
        case_is_newline(name, nls[i]);
    }

    printf("DONE\n");
    return 0;
}
