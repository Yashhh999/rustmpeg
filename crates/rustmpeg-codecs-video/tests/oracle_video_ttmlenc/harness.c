/* Oracle harness for the verbatim libavcodec/ttmlenc.c (FFmpeg release/9.1).
 *
 * Build (in-tree FFmpeg 9.1 static build, --disable-asm --enable-static):
 *   FF=/path/to/ffmpeg-9.1
 *   gcc -O2 -fwrapv -I"$FF" -I"$FF/libavcodec" -I"$FF/libavutil" \
 *       -I"$FF/libswresample" harness.c \
 *       "$FF/libavcodec/libavcodec.a" "$FF/libswresample/libswresample.a" \
 *       "$FF/libavutil/libavutil.a" \
 *       -lm -lz -latomic -pthread -llzma -o harness
 * Run: ./harness > dump.txt
 *
 * ttmlenc.c is #included verbatim (sha256
 * 41db84aa6d6810f912afe12a463a5da6a592abb1c2361c63de1a438747716b53,
 * 392 lines). The real libavcodec / libavutil static libraries provide
 * ff_ass_split(), AVBPrint, av_log, av_rescale and the generic
 * avcodec_open2() / avcodec_encode_subtitle() layer, i.e. exactly the code
 * path the ffmpeg CLI uses. The harness dumps every deterministic input and
 * output as hex; the Rust test replays them.
 *
 * NOTE: avcodec_free_context() frees avctx->subtitle_header, so the header
 * must be heap-allocated (av_strdup), not a static string.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavcodec/avcodec.h"
#include "libavutil/avstring.h"
#include "libavutil/mem.h"

#include "ttmlenc.c"

/* ------------------------------------------------------------------ */
/* dump helpers                                                        */
/* ------------------------------------------------------------------ */

static void dump_hex(const uint8_t *data, size_t len)
{
    for (size_t i = 0; i < len; i++)
        printf("%02x", data[i]);
}

static void dump_hex_line(const char *tag, const uint8_t *data, size_t len)
{
    printf("%s ", tag);
    dump_hex(data, len);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* ASS headers                                                         */
/* ------------------------------------------------------------------ */

#define SCRIPT_INFO(resx, resy) \
    "[Script Info]\n" \
    "ScriptType: v4.00+\n" \
    "PlayResX: " resx "\n" \
    "PlayResY: " resy "\n" \
    "ScaledBorderAndShadow: yes\n" \
    "YCbCr Matrix: None\n" \
    "\n"

#define STYLES_FORMAT \
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"

#define EVENTS_FORMAT \
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"

#define STYLE_DEFAULT \
    "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"

static const char HEADER_DEFAULT[] =
    SCRIPT_INFO("384", "288")
    "[V4+ Styles]\n"
    STYLES_FORMAT
    STYLE_DEFAULT
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

/* All nine ASS alignments, plus varied fonts/sizes/margins. */
static const char HEADER_STYLES[] =
    SCRIPT_INFO("640", "480")
    "[V4+ Styles]\n"
    STYLES_FORMAT
    "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"
    "Style: A1,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,1,10,10,10,1\n"
    "Style: A2,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"
    "Style: A3,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,3,10,10,10,1\n"
    "Style: A4,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,4,10,10,10,1\n"
    "Style: A5,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,5,10,10,10,1\n"
    "Style: A6,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,6,10,10,10,1\n"
    "Style: A7,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,7,10,10,10,1\n"
    "Style: A8,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,8,10,10,10,1\n"
    "Style: A9,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,9,10,10,10,1\n"
    "Style: TopLeft,Arial,20,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,7,20,30,40,1\n"
    "Style: BottomRight,Serif,12,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,3,5,6,7,1\n"
    "Style: MidLeft,Verdana,18,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,4,0,0,0,1\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

/* Custom Format: Fontname is absent -> style.font_name == NULL. */
static const char HEADER_CUSTOM_FORMAT[] =
    SCRIPT_INFO("320", "240")
    "[V4+ Styles]\n"
    "Format: Name, Fontsize, Alignment, MarginL, MarginR, MarginV\n"
    "Style: Custom,16,2,10,10,10\n"
    "Style: CustomTop,24,7,0,0,0\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

/* SSA (V4) header: alignment conversion a + ((a&4)>>1) - 5*(a&8 != 0). */
static const char HEADER_SSA[] =
    "[Script Info]\n"
    "ScriptType: v4.00\n"
    "PlayResX: 384\n"
    "PlayResY: 288\n"
    "\n"
    "[V4 Styles]\n"
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, TertiaryColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, AlphaLevel, Encoding\n"
    "Style: Ssa,Font,16,&Hffffff,&Hffffff,&H0,&H0,0,0,1,1,0,2,10,10,10,0,1\n"
    "Style: SsaTop,Font,16,&Hffffff,&Hffffff,&H0,&H0,0,0,1,1,0,7,10,10,10,0,1\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

/* Style name and font name carry XML-special characters. */
static const char HEADER_SPECIAL[] =
    SCRIPT_INFO("384", "288")
    "[V4+ Styles]\n"
    STYLES_FORMAT
    "Style: A&B<C>D\"E'F,Arial&<>\"',16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

/* Invalid headers: each must make ttml_encode_init fail. */
static const char HEADER_NO_PLAYRES[] =
    "[Script Info]\n"
    "ScriptType: v4.00+\n"
    "\n"
    "[V4+ Styles]\n"
    STYLES_FORMAT
    STYLE_DEFAULT
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

static const char HEADER_BAD_FONTSIZE[] =
    SCRIPT_INFO("384", "288")
    "[V4+ Styles]\n"
    STYLES_FORMAT
    "Style: Default,Arial,-5,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

static const char HEADER_BAD_MARGIN[] =
    SCRIPT_INFO("384", "288")
    "[V4+ Styles]\n"
    STYLES_FORMAT
    "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,-1,10,1\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

static const char HEADER_BAD_ALIGN[] =
    SCRIPT_INFO("384", "288")
    "[V4+ Styles]\n"
    STYLES_FORMAT
    "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,0,10,10,10,1\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

/* Style line with no fields at all: name stays NULL. */
static const char HEADER_NO_NAME[] =
    SCRIPT_INFO("384", "288")
    "[V4+ Styles]\n"
    STYLES_FORMAT
    "Style:\n"
    "\n"
    "[Events]\n"
    EVENTS_FORMAT;

static const char HEADER_EMPTY[] = "";

/* ------------------------------------------------------------------ */
/* dialogue lines                                                      */
/* ------------------------------------------------------------------ */

#define D_PLAIN      "1,0,Default,,0,0,0,,Hello world"
#define D_OVERRIDES \
    "1,0,Default,,0,0,0,,{\\b1}bold{\\b0} {\\i1}it{\\i0} {\\u1}un{\\u0} " \
    "{\\c&HFF0000&}red{\\c} {\\1c&H00FF00&}green{\\1c} {\\alpha&H80&}a{\\alpha} " \
    "{\\fnSerif}serif{\\fn} {\\fs24}big{\\fs} {\\pos(10,20)}pos " \
    "{\\move(0,0,100,100)}move {\\org(5,5)}org {\\kf100}kara {\\rTopLeft}reset"
#define D_NEWLINES   "1,0,Default,,0,0,0,,Line1\\NLine2\\nLine3"
#define D_XML        "1,0,Default,,0,0,0,,a & b < c > d \"e\" 'f'"
#define D_UNICODE    "1,0,Default,,0,0,0,,h\xc3\xa9llo \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x8e\x89"
#define D_EMPTY      "1,0,Default,,0,0,0,,"
#define D_UNCLOSED   "1,0,Default,,0,0,0,,unclosed {\\b1"
#define D_UNKNOWN    "1,0,Default,,0,0,0,,{\\zzz}text"
#define D_LITERAL    "1,0,Default,,0,0,0,,a {b} c {\\} d } e"
#define D_MULTI1     "1,0,Default,,0,0,0,,first"
#define D_MULTI2     "1,0,TopLeft,,0,0,0,,second"
#define D_TEXT       "plain text rect"
#define D_REGION     "1,0,TopLeft,,0,0,0,,region"
#define D_SPECIAL_REGION "1,0,A&B<C>D\"E'F,,0,0,0,,special"
#define D_CUSTOM     "1,0,Custom,,0,0,0,,custom"
#define D_SSA        "1,0,Ssa,,0,0,0,,ssa"
#define D_SSATOP     "1,0,SsaTop,,0,0,0,,ssatop"

/* ------------------------------------------------------------------ */
/* case table                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    int type;
    const char *str;
} RectDef;

typedef struct {
    int n_rects;
    const RectDef *rects;
} SubDef;

typedef struct {
    const char *name;
    const char *header;
    int err;
    int n_subs;
    const SubDef *subs;
    int buf_size;
} CaseDef;

static RectDef r_plain[]      = { { SUBTITLE_ASS, D_PLAIN } };
static RectDef r_overrides[]  = { { SUBTITLE_ASS, D_OVERRIDES } };
static RectDef r_newlines[]   = { { SUBTITLE_ASS, D_NEWLINES } };
static RectDef r_xml[]        = { { SUBTITLE_ASS, D_XML } };
static RectDef r_unicode[]    = { { SUBTITLE_ASS, D_UNICODE } };
static RectDef r_empty[]      = { { SUBTITLE_ASS, D_EMPTY } };
static RectDef r_unclosed[]   = { { SUBTITLE_ASS, D_UNCLOSED } };
static RectDef r_unknown[]    = { { SUBTITLE_ASS, D_UNKNOWN } };
static RectDef r_literal[]    = { { SUBTITLE_ASS, D_LITERAL } };
static RectDef r_multi[]      = { { SUBTITLE_ASS, D_MULTI1 },
                                  { SUBTITLE_ASS, D_MULTI2 } };
static RectDef r_text[]       = { { SUBTITLE_TEXT, D_TEXT } };
static RectDef r_region[]     = { { SUBTITLE_ASS, D_REGION } };
static RectDef r_special[]    = { { SUBTITLE_ASS, D_SPECIAL_REGION } };
static RectDef r_custom[]     = { { SUBTITLE_ASS, D_CUSTOM } };
static RectDef r_ssa[]        = { { SUBTITLE_ASS, D_SSA } };
static RectDef r_ssatop[]     = { { SUBTITLE_ASS, D_SSATOP } };
static RectDef r_big[]        = { { SUBTITLE_ASS, NULL } }; /* filled in main */
static RectDef r_bom[]        = { { SUBTITLE_ASS, D_PLAIN } };
static RectDef r_none[]       = { };

static RectDef r_align[9];

static SubDef s_plain[]     = { { 1, r_plain } };
static SubDef s_overrides[] = { { 1, r_overrides } };
static SubDef s_newlines[]  = { { 1, r_newlines } };
static SubDef s_xml[]       = { { 1, r_xml } };
static SubDef s_unicode[]   = { { 1, r_unicode } };
static SubDef s_empty[]     = { { 1, r_empty } };
static SubDef s_unclosed[]  = { { 1, r_unclosed } };
static SubDef s_unknown[]   = { { 1, r_unknown } };
static SubDef s_literal[]   = { { 1, r_literal } };
static SubDef s_multi[]     = { { 2, r_multi } };
static SubDef s_text[]      = { { 1, r_text } };
static SubDef s_norects[]   = { { 0, r_none } };
static SubDef s_region[]    = { { 1, r_region } };
static SubDef s_special[]   = { { 1, r_special } };
static SubDef s_custom[]    = { { 1, r_custom } };
static SubDef s_ssa[]       = { { 1, r_ssa } };
static SubDef s_ssatop[]    = { { 1, r_ssatop } };
static SubDef s_big[]       = { { 1, r_big } };
static SubDef s_bom[]       = { { 1, r_bom } };
static SubDef s_multi_sub[] = { { 1, r_plain }, { 1, r_region }, { 1, r_newlines } };
static SubDef s_align[9];

static CaseDef cases[] = {
    { "plain",            HEADER_DEFAULT,      0, 1, s_plain,     65536 },
    { "overrides",        HEADER_DEFAULT,      0, 1, s_overrides, 65536 },
    { "newlines",         HEADER_DEFAULT,      0, 1, s_newlines,  65536 },
    { "xml_special",      HEADER_DEFAULT,      0, 1, s_xml,       65536 },
    { "unicode",          HEADER_DEFAULT,      0, 1, s_unicode,   65536 },
    { "empty_text",       HEADER_DEFAULT,      0, 1, s_empty,     65536 },
    { "unclosed_warn",    HEADER_DEFAULT,      0, 1, s_unclosed,  65536 },
    { "unclosed_explode", HEADER_DEFAULT,      8, 1, s_unclosed,  65536 },
    { "unknown_code",     HEADER_DEFAULT,      0, 1, s_unknown,   65536 },
    { "literal_braces",   HEADER_DEFAULT,      0, 1, s_literal,   65536 },
    { "multi_rect",       HEADER_STYLES,       0, 1, s_multi,     65536 },
    { "non_ass",          HEADER_DEFAULT,      0, 1, s_text,      65536 },
    { "no_rects",         HEADER_DEFAULT,      0, 1, s_norects,   65536 },
    { "small_buf",        HEADER_DEFAULT,      0, 1, s_plain,     10 },
    { "zero_buf",         HEADER_DEFAULT,      0, 1, s_plain,     0 },
    { "empty_zero_buf",   HEADER_DEFAULT,      0, 1, s_empty,     0 },
    { "style_region",     HEADER_STYLES,       0, 1, s_region,    65536 },
    { "style_special",    HEADER_SPECIAL,      0, 1, s_special,   65536 },
    { "custom_format",    HEADER_CUSTOM_FORMAT, 0, 1, s_custom,   65536 },
    { "ssa",              HEADER_SSA,          0, 1, s_ssa,       65536 },
    { "ssa_top",         HEADER_SSA,          0, 1, s_ssatop,    65536 },
    { "multi_sub",        HEADER_STYLES,       0, 3, s_multi_sub, 65536 },
    { "big_text",         HEADER_DEFAULT,      0, 1, s_big,       65536 },
    { "bom",              NULL,                0, 1, s_bom,       65536 },
    { "all_alignments",   HEADER_STYLES,       0, 9, s_align,     65536 },
    { "err_valid",        HEADER_DEFAULT,      8, 1, s_plain,     65536 },
    { "res_big",          HEADER_STYLES,       0, 1, s_region,    65536 },
    { "no_playres",       HEADER_NO_PLAYRES,   0, 0, NULL,        65536 },
    { "bad_fontsize",     HEADER_BAD_FONTSIZE, 0, 0, NULL,        65536 },
    { "bad_margin",       HEADER_BAD_MARGIN,   0, 0, NULL,        65536 },
    { "bad_align",        HEADER_BAD_ALIGN,    0, 0, NULL,        65536 },
    { "no_name",          HEADER_NO_NAME,      0, 0, NULL,        65536 },
    { "empty_header",     HEADER_EMPTY,        0, 0, NULL,        65536 },
};

/* ------------------------------------------------------------------ */
/* runtime-initialized inputs                                          */
/* ------------------------------------------------------------------ */

static char big_text[8192];
static char header_bom[sizeof(HEADER_DEFAULT) + 4];

static void init_inputs(void)
{
    /* ~5000 bytes of dialogue: exercises AVBPrint growth in ttml_text_cb. */
    static const char prefix[] = "1,0,Default,,0,0,0,,";
    size_t i = sizeof(prefix) - 1;
    memcpy(big_text, prefix, i);
    for (int k = 0; k < 2500; k++)
        big_text[i++] = 'A';
    memcpy(big_text + i, "{\\b1}B{\\b0}", 11);
    i += 11;
    for (int k = 0; k < 2500; k++)
        big_text[i++] = 'C';
    big_text[i] = 0;
    r_big[0].str = big_text;

    memcpy(header_bom, "\xef\xbb\xbf", 3);
    strcpy(header_bom + 3, HEADER_DEFAULT);
    cases[23].header = header_bom; /* "bom" */

    for (int k = 0; k < 9; k++) {
        static const char *names[9] = { "A1", "A2", "A3", "A4", "A5",
                                        "A6", "A7", "A8", "A9" };
        static char dialogs[9][64];
        snprintf(dialogs[k], sizeof(dialogs[k]),
                 "1,0,%s,,0,0,0,,alignment %d", names[k], k + 1);
        r_align[k].type = SUBTITLE_ASS;
        r_align[k].str = dialogs[k];
        s_align[k].n_rects = 1;
        s_align[k].rects = &r_align[k];
    }
}

/* ------------------------------------------------------------------ */
/* one case                                                            */
/* ------------------------------------------------------------------ */

static void run_case(const CaseDef *c)
{
    printf("CASE %s\n", c->name);
    dump_hex_line("HDR", (const uint8_t *)c->header, strlen(c->header));
    printf("ERR %d\n", c->err);
    printf("NSUB %d\n", c->n_subs);
    for (int s = 0; s < c->n_subs; s++) {
        printf("SUB\n");
        for (int r = 0; r < c->subs[s].n_rects; r++) {
            printf("RECT %d ", c->subs[s].rects[r].type);
            dump_hex((const uint8_t *)c->subs[s].rects[r].str,
                     strlen(c->subs[s].rects[r].str));
            printf("\n");
        }
        printf("END_SUB\n");
    }
    printf("BUF %d\n", c->buf_size);

    const AVCodec *codec = avcodec_find_encoder(AV_CODEC_ID_TTML);
    AVCodecContext *avctx = avcodec_alloc_context3(codec);
    if (!avctx) {
        printf("OPEN -12\nEND_CASE\n");
        return;
    }
    avctx->time_base = (AVRational){ 1, 1000 };
    /* avcodec_free_context() frees subtitle_header: heap copy required. */
    avctx->subtitle_header = (uint8_t *)av_strdup(c->header);
    avctx->subtitle_header_size = (int)strlen(c->header);
    avctx->err_recognition = c->err;

    int ret = avcodec_open2(avctx, codec, NULL);
    printf("OPEN %d\n", ret);
    if (ret < 0) {
        avcodec_free_context(&avctx);
        printf("END_CASE\n");
        return;
    }

    printf("XSIZE %d\n", avctx->extradata_size);
    dump_hex_line("XDATA", avctx->extradata, (size_t)avctx->extradata_size);

    for (int s = 0; s < c->n_subs; s++) {
        AVSubtitle sub = { 0 };
        AVSubtitleRect rect_store[8];
        AVSubtitleRect *rects[8];
        sub.num_rects = (unsigned)c->subs[s].n_rects;
        sub.format = 0;
        for (int r = 0; r < sub.num_rects; r++) {
            memset(&rect_store[r], 0, sizeof(rect_store[r]));
            rect_store[r].type = c->subs[s].rects[r].type;
            if (rect_store[r].type == SUBTITLE_ASS)
                rect_store[r].ass = (char *)c->subs[s].rects[r].str;
            else
                rect_store[r].text = (char *)c->subs[s].rects[r].str;
            rects[r] = &rect_store[r];
        }
        sub.rects = rects;

        uint8_t *buf = calloc(1, (size_t)(c->buf_size ? c->buf_size : 1));
        ret = avcodec_encode_subtitle(avctx, buf, c->buf_size, &sub);
        printf("ENC %d ", ret);
        if (ret > 0)
            dump_hex(buf, (size_t)ret);
        printf("\n");
        free(buf);
    }

    avcodec_free_context(&avctx);
    printf("END_CASE\n");
}

int main(void)
{
    setbuf(stdout, NULL);
    av_log_set_level(AV_LOG_QUIET);
    init_inputs();
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
        run_case(&cases[i]);
    return 0;
}
