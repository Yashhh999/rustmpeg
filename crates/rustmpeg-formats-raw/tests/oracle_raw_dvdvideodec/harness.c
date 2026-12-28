/*
 * harness.c — deterministic C-harness oracle for libavformat/dvdvideodec.c
 * (FFmpeg release/9.1, commit 08fe207).
 *
 * Compiles the VERBATIM dvdvideodec.c against the configured FFmpeg 9.1
 * source tree (/home/vscode/ffmpeg9) for the libavformat/libavcodec/
 * libavutil side, and against the libdvdread/libdvdnav public headers
 * (include/) for the DVD types.  libdvdread and libdvdnav themselves are
 * replaced by scripted mocks (the real libraries are not built on this
 * host), and the MPEG-PS sub-demuxer is replaced by a scripted
 * av_read_frame stub: dvdvideodec.c only reaches it through
 * av_read_frame / avformat_open_input / avformat_close_input /
 * ffio_init_context / ff_copy_whiteblacklists / ff_mpegps_demuxer.
 *
 * The harness drives the demuxer's entry points directly (the static
 * functions are visible because dvdvideodec.c is #included) and dumps a
 * deterministic, line-oriented transcript:
 *
 *   OPT <name> <value>                 option table
 *   ANALYZE_VIDEO <...>                dvdvideo_video_stream_analyze
 *   ANALYZE_AUDIO <...>                dvdvideo_audio_stream_analyze
 *   ANALYZE_SUBP  <...>                dvdvideo_subp_stream_analyze
 *   PROMISE_CELL <...>                 dvdvideo_is_cell_promising
 *   PROMISE_PGC  <...>                 dvdvideo_is_pgc_promising
 *   PBP <i> ret <r> nav <n> ...        dvdvideo_play_next_ps_block trace
 *   MBP <i> ret <r> nav <n> ...        dvdvideo_menu_next_ps_block trace
 *   HEADER ret <r>                     dvdvideo_read_header
 *   STREAM <i> ...                     resulting streams
 *   CHAPTER <i> ...                    resulting chapters
 *   DURATION <n>                       s->duration
 *   PKT <i> ret <r> ...                dvdvideo_read_packet trace
 *   SEEK <i> ret <r> ...               dvdvideo_read_seek trace
 *   CLOSE ret <r>                      dvdvideo_close
 *
 * The Rust oracle test (crates/rustmpeg-formats-raw/tests/
 * oracle_raw_dvdvideodec.rs) replays the same scenarios through the port
 * and compares the transcript byte-for-byte.
 *
 * Build (from this directory):
 *   gcc -O2 -fwrapv -ffp-contract=off -Wall -Wextra \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavformat \
 *       -I/home/vscode/ffmpeg9/libavcodec -I/home/vscode/ffmpeg9/libavutil \
 *       -I./include -o harness harness.c nav_read.c \
 *       /home/vscode/ffmpeg9/libavformat/libavformat.a \
 *       /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
 *       /home/vscode/ffmpeg9/libswresample/libswresample.a \
 *       /home/vscode/ffmpeg9/libswscale/libswscale.a \
 *       /home/vscode/ffmpeg9/libavutil/libavutil.a \
 *       -lm -latomic -lbz2 -lz -lcurl -llzma -pthread \
 *       -Wl,--allow-multiple-definition
 *   ./harness > fixture.txt
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <errno.h>

#include <dvdread/dvd_reader.h>
#include <dvdread/ifo_read.h>
#include <dvdread/ifo_types.h>
#include <dvdread/nav_read.h>
#include <dvdnav/dvdnav.h>

#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/opt.h>
#include <libavutil/samplefmt.h>
#include <libavutil/channel_layout.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/internal.h>

#include "avformat.h"
#include "avio_internal.h"
#include "demux.h"
#include "internal.h"
#include "url.h"
#include "dvdclut.h"
#include "avlanguage.h"

/* ==================================================================== */
/* sub-demuxer stubs                                                     */
/* ==================================================================== */

const FFInputFormat ff_mpegps_demuxer = {0};

int ff_copy_whiteblacklists(AVFormatContext *dst, const AVFormatContext *src)
{
    (void)dst; (void)src;
    return 0;
}

void ffio_init_context(FFIOContext *s, unsigned char *buffer, int buffer_size,
                       int write_flag, void *opaque,
                       int (*read_packet)(void *, uint8_t *, int),
                       int (*write_packet)(void *, const uint8_t *, int),
                       int64_t (*seek)(void *, int64_t, int))
{
    (void)buffer_size; (void)write_flag; (void)opaque;
    (void)read_packet; (void)write_packet; (void)seek;
    memset(s, 0, sizeof(*s));
    s->pub.buffer = buffer;
    s->pub.buffer_size = buffer_size;
}

int avformat_open_input(AVFormatContext **ps, const char *url,
                        const AVInputFormat *fmt, AVDictionary **options)
{
    (void)url; (void)fmt; (void)options;
    if (ps) *ps = NULL;
    return 0;
}

void avformat_close_input(AVFormatContext **ps)
{
    if (ps) *ps = NULL;
}

/* scripted sub-demux packets (what a real MPEG-PS demuxer would emit) */
typedef struct {
    int stream_index;
    int64_t pts, dts;
    int flags;
    int size;
    uint8_t data[8192];
} SubPacket;

static SubPacket g_sub[512];
static int g_nb_sub;
static int g_sub_idx;

int av_read_frame(AVFormatContext *s, AVPacket *pkt)
{
    (void)s;
    if (g_sub_idx >= g_nb_sub)
        return AVERROR_EOF;
    SubPacket *sp = &g_sub[g_sub_idx++];
    if (av_new_packet(pkt, sp->size) < 0)
        return AVERROR(ENOMEM);
    memcpy(pkt->data, sp->data, sp->size);
    pkt->stream_index = sp->stream_index;
    pkt->pts = sp->pts;
    pkt->dts = sp->dts;
    pkt->flags = sp->flags;
    return 0;
}

/* PCI_START_BYTE is defined identically inside dvdvideodec.c; the mock
 * needs it before that #include, so define it here (identical
 * redefinition is permitted by C11 6.10.3p2). */
#ifndef PCI_START_BYTE
#define PCI_START_BYTE 45
#endif

/* ==================================================================== */
/* libdvdread mock                                                       */
/* ==================================================================== */

static ifo_handle_t g_vmg_ifo;
static ifo_handle_t g_vts_ifo;
static uint8_t *g_vob;
static size_t g_vob_len;

dvd_reader_t *DVDOpen2(void *priv, const dvd_logger_cb *logcb, const char *path)
{
    (void)priv; (void)logcb; (void)path;
    return (dvd_reader_t *)1;
}

void DVDClose(dvd_reader_t *dvd) { (void)dvd; }

ifo_handle_t *ifoOpen(dvd_reader_t *dvd, int title)
{
    (void)dvd;
    if (title == 0)
        return &g_vmg_ifo;
    return &g_vts_ifo;
}

void ifoClose(ifo_handle_t *ifo) { (void)ifo; }

dvd_file_t *DVDOpenFile(dvd_reader_t *dvd, int titlenum, dvd_read_domain_t domain)
{
    (void)dvd; (void)titlenum; (void)domain;
    return (dvd_file_t *)1;
}

void DVDCloseFile(dvd_file_t *file) { (void)file; }

ssize_t DVDReadBlocks(dvd_file_t *file, int offset, size_t block_count,
                      unsigned char *data)
{
    (void)file;
    size_t need = (size_t)offset * 2048 + block_count * 2048;
    if (need > g_vob_len)
        return -1;
    memcpy(data, g_vob + (size_t)offset * 2048, block_count * 2048);
    return (ssize_t)block_count;
}

/* ==================================================================== */
/* libdvdnav mock                                                        */
/* ==================================================================== */

#define DVDNAV_OK 1
#define DVDNAV_ERR 0

typedef struct {
    int event;
    int len;
    /* 4096: navRead_DSI reads DSI_START_BYTE + DSI_BYTES = 2049 bytes,
     * one past a 2048-byte block (upstream quirk); pad to avoid the
     * harness itself reading out of bounds. */
    uint8_t data[4096];
} NavEvent;

static NavEvent g_events[512];
static int g_nb_events;
static int g_event_idx;

static pci_t g_pci;
static dsi_t g_dsi;
static int g_has_nav;
static int64_t g_current_time;
static int g_cur_title = 1, g_cur_ptt = 1, g_cur_pgcn = 1, g_cur_pgn = 1;
static int g_cur_angle = 1, g_cur_nb_angles = 1;
static int g_is_domain_vts = 1;
static int g_region_mask = 0xff;
static uint64_t *g_chapter_times;
static uint64_t g_chapter_duration;
static uint32_t g_nb_chapters;
static int g_time_search_ok = 1;
static int g_angle_change_ok = 1;
static int g_open_ok = 1;

dvdnav_status_t dvdnav_open2(dvdnav_t **dest, void *priv,
                             const dvdnav_logger_cb *logcb,
                             const char *path)
{
    (void)priv; (void)logcb; (void)path;
    if (!g_open_ok)
        return DVDNAV_ERR;
    *dest = (dvdnav_t *)1;
    return DVDNAV_OK;
}

dvdnav_status_t dvdnav_close(dvdnav_t *self) { (void)self; return DVDNAV_OK; }

const char *dvdnav_err_to_string(dvdnav_t *self) { (void)self; return "mock"; }

dvdnav_status_t dvdnav_set_readahead_flag(dvdnav_t *self, int32_t flag)
{ (void)self; (void)flag; return DVDNAV_OK; }
dvdnav_status_t dvdnav_set_PGC_positioning_flag(dvdnav_t *self, int32_t flag)
{ (void)self; (void)flag; return DVDNAV_OK; }
dvdnav_status_t dvdnav_get_region_mask(dvdnav_t *self, int32_t *mask)
{ (void)self; *mask = g_region_mask; return DVDNAV_OK; }
dvdnav_status_t dvdnav_set_region_mask(dvdnav_t *self, int32_t mask)
{ (void)self; (void)mask; return DVDNAV_OK; }
dvdnav_status_t dvdnav_program_play(dvdnav_t *self, int32_t title, int32_t pgcn, int32_t pgn)
{ (void)self; (void)title; (void)pgcn; (void)pgn; return DVDNAV_OK; }
dvdnav_status_t dvdnav_part_play(dvdnav_t *self, int32_t title, int32_t part)
{ (void)self; (void)title; (void)part; return DVDNAV_OK; }

dvdnav_status_t dvdnav_current_title_program(dvdnav_t *self, int32_t *title,
                                             int32_t *pgcn, int32_t *pgn)
{
    (void)self;
    *title = g_cur_title; *pgcn = g_cur_pgcn; *pgn = g_cur_pgn;
    return DVDNAV_OK;
}

dvdnav_status_t dvdnav_angle_change(dvdnav_t *self, int32_t angle)
{
    (void)self; (void)angle;
    return g_angle_change_ok ? DVDNAV_OK : DVDNAV_ERR;
}

uint32_t dvdnav_describe_title_chapters(dvdnav_t *self, int32_t title,
                                        uint64_t **times, uint64_t *duration)
{
    (void)self; (void)title;
    /* the demuxer free()s the returned array (it is not av_malloc'd) */
    uint64_t *t = malloc(sizeof(uint64_t) * (g_nb_chapters ? g_nb_chapters : 1));
    if (!t) { *times = NULL; *duration = 0; return 0; }
    for (uint32_t i = 0; i < g_nb_chapters; i++)
        t[i] = g_chapter_times ? g_chapter_times[i] : 0;
    *times = t;
    *duration = g_chapter_duration;
    return g_nb_chapters;
}

int64_t dvdnav_get_current_time(dvdnav_t *self) { (void)self; return g_current_time; }

dvdnav_status_t dvdnav_get_next_block(dvdnav_t *self, uint8_t *buf,
                                      int32_t *event, int32_t *len)
{
    (void)self;
    if (g_event_idx >= g_nb_events) {
        *event = 8; /* DVDNAV_STOP */
        *len = 0;
        return DVDNAV_OK;
    }
    NavEvent *e = &g_events[g_event_idx++];
    memcpy(buf, e->data, e->len);
    *event = e->event;
    *len = e->len;
    if (e->event == 7 /* DVDNAV_NAV_PACKET */) {
        navRead_PCI(&g_pci, e->data + PCI_START_BYTE);
        navRead_DSI(&g_dsi, e->data + DSI_START_BYTE);
        g_has_nav = 1;
        g_current_time = g_pci.pci_gi.vobu_e_ptm;
    }
    return DVDNAV_OK;
}

dvdnav_status_t dvdnav_current_title_info(dvdnav_t *self, int32_t *title, int32_t *part)
{
    (void)self;
    *title = g_cur_title; *part = g_cur_ptt;
    return DVDNAV_OK;
}

int8_t dvdnav_is_domain_vts(dvdnav_t *self) { (void)self; return g_is_domain_vts; }

dvdnav_status_t dvdnav_get_angle_info(dvdnav_t *self, int32_t *angle, int32_t *nb)
{
    (void)self;
    *angle = g_cur_angle; *nb = g_cur_nb_angles;
    return DVDNAV_OK;
}

pci_t *dvdnav_get_current_nav_pci(dvdnav_t *self) { (void)self; return g_has_nav ? &g_pci : NULL; }
dsi_t *dvdnav_get_current_nav_dsi(dvdnav_t *self) { (void)self; return g_has_nav ? &g_dsi : NULL; }

dvdnav_status_t dvdnav_wait_skip(dvdnav_t *self) { (void)self; return DVDNAV_OK; }
dvdnav_status_t dvdnav_still_skip(dvdnav_t *self) { (void)self; return DVDNAV_OK; }
dvdnav_status_t dvdnav_time_search(dvdnav_t *self, uint64_t time)
{ (void)self; (void)time; return g_time_search_ok ? DVDNAV_OK : DVDNAV_ERR; }

/* ==================================================================== */
/* the demuxer under test                                                */
/* ==================================================================== */

#include "dvdvideodec.c"

/* ==================================================================== */
/* transcript helpers                                                    */
/* ==================================================================== */

static void dump_hex(const uint8_t *p, int n)
{
    for (int i = 0; i < n; i++)
        printf("%02x", p[i]);
}

static void dump_rational(const char *tag, AVRational q)
{
    printf(" %s %d/%d", tag, q.num, q.den);
}

/* ==================================================================== */
/* scenario construction                                                 */
/* ==================================================================== */

/* static storage for the synthetic IFO */
static vmgi_mat_t s_vmgi_mat;
static tt_srpt_t s_tt_srpt;
static title_info_t s_title_info[4];
static vtsi_mat_t s_vtsi_mat;
static pgcit_t s_vts_pgcit;
static pgci_srp_t s_pgci_srp[4];
static pgc_t s_pgc[4];
static uint8_t s_program_map[4][256];
static cell_playback_t s_cell_playback[4][256];
static vts_ptt_srpt_t s_vts_ptt_srpt;
static ttu_t s_ttu[4];
static ptt_info_t s_ptt_info[4][256];
static audio_attr_t s_vts_audio_attr[8];
static subp_attr_t s_vts_subp_attr[32];
static pgci_ut_t s_pgci_ut;
static pgci_lu_t s_pgci_lu[4];
static pgcit_t s_menu_pgcit[4];
static pgci_srp_t s_menu_pgci_srp[4][4];
static pgc_t s_menu_pgc[4][4];
static uint8_t s_menu_program_map[4][4][256];
static cell_playback_t s_menu_cell_playback[4][4][256];

static void set_video_attr(video_attr_t *v, int mpeg_version, int video_format,
                           int dar, int permitted_df, int picture_size)
{
    memset(v, 0, sizeof(*v));
    v->mpeg_version = mpeg_version;
    v->video_format = video_format;
    v->display_aspect_ratio = dar;
    v->permitted_df = permitted_df;
    v->picture_size = picture_size;
}

static void set_audio_attr(audio_attr_t *a, int audio_format, int quantization,
                           int sample_frequency, int channels, uint16_t lang_code,
                           int lang_extension, int code_extension, int application_mode)
{
    memset(a, 0, sizeof(*a));
    a->audio_format = audio_format;
    a->quantization = quantization;
    a->sample_frequency = sample_frequency;
    a->channels = channels;
    a->lang_code = lang_code;
    a->lang_extension = lang_extension;
    a->code_extension = code_extension;
    a->application_mode = application_mode;
}

static void set_subp_attr(subp_attr_t *s, int code_mode, int type,
                          uint16_t lang_code, int lang_extension, int code_extension)
{
    memset(s, 0, sizeof(*s));
    s->code_mode = code_mode;
    s->type = type;
    s->lang_code = lang_code;
    s->lang_extension = lang_extension;
    s->code_extension = code_extension;
}

static void set_cell(cell_playback_t *c, int hour, int minute, int second,
                     int frame_u, uint32_t first_sector, uint32_t last_sector)
{
    memset(c, 0, sizeof(*c));
    c->playback_time.hour = hour;
    c->playback_time.minute = minute;
    c->playback_time.second = second;
    c->playback_time.frame_u = frame_u;
    c->first_sector = first_sector;
    c->last_sector = last_sector;
}

/* Build a title-playback IFO: 1 title, 1 angle, 2 PTTs, 1 PGC with 2
 * programs / 2 cells, 1 AC3 audio + 1 subp stream. */
static void build_title_ifo(void)
{
    memset(&s_vmgi_mat, 0, sizeof(s_vmgi_mat));
    memset(&s_tt_srpt, 0, sizeof(s_tt_srpt));
    memset(&s_vtsi_mat, 0, sizeof(s_vtsi_mat));
    memset(&s_vts_pgcit, 0, sizeof(s_vts_pgcit));
    memset(&s_vts_ptt_srpt, 0, sizeof(s_vts_ptt_srpt));
    memset(s_title_info, 0, sizeof(s_title_info));
    memset(s_pgci_srp, 0, sizeof(s_pgci_srp));
    memset(s_pgc, 0, sizeof(s_pgc));
    memset(s_program_map, 0, sizeof(s_program_map));
    memset(s_cell_playback, 0, sizeof(s_cell_playback));
    memset(s_ttu, 0, sizeof(s_ttu));
    memset(s_ptt_info, 0, sizeof(s_ptt_info));
    memset(s_vts_audio_attr, 0, sizeof(s_vts_audio_attr));
    memset(s_vts_subp_attr, 0, sizeof(s_vts_subp_attr));

    /* VMG */
    s_vmgi_mat.nr_of_vmgm_audio_streams = 0;
    s_vmgi_mat.nr_of_vmgm_subp_streams = 0;
    s_tt_srpt.nr_of_srpts = 1;
    s_tt_srpt.title = s_title_info;
    s_title_info[0].nr_of_angles = 1;
    s_title_info[0].nr_of_ptts = 2;
    s_title_info[0].title_set_nr = 1;
    s_title_info[0].vts_ttn = 1;

    /* VTS */
    s_vtsi_mat.nr_of_vts_audio_streams = 1;
    s_vtsi_mat.nr_of_vts_subp_streams = 1;
    set_video_attr(&s_vtsi_mat.vts_video_attr, 0, 0, 0, 0, 0); /* MPEG1 4:3 D1 */
    set_audio_attr(&s_vtsi_mat.vts_audio_attr[0], 0, 0, 0, 1, 0x656e, 0, 0, 0); /* AC3 2ch en */
    set_subp_attr(&s_vtsi_mat.vts_subp_attr[0], 0, 1, 0x656e, 0, 0);

    /* VTS PTT SRPT: 2 PTTs */
    s_vts_ptt_srpt.nr_of_srpts = 2;
    s_vts_ptt_srpt.title = s_ttu;
    s_ttu[0].nr_of_ptts = 1;
    s_ttu[0].ptt = s_ptt_info[0];
    s_ttu[1].nr_of_ptts = 1;
    s_ttu[1].ptt = s_ptt_info[1];
    s_ptt_info[0][0].pgcn = 1; s_ptt_info[0][0].pgn = 1;
    s_ptt_info[1][0].pgcn = 1; s_ptt_info[1][0].pgn = 2;

    /* VTS PGCIT: 1 PGC */
    s_vts_pgcit.nr_of_pgci_srp = 1;
    s_vts_pgcit.pgci_srp = s_pgci_srp;
    s_pgci_srp[0].pgc = &s_pgc[0];
    s_pgc[0].nr_of_programs = 2;
    s_pgc[0].nr_of_cells = 2;
    s_pgc[0].pg_playback_mode = 0;
    s_pgc[0].playback_time.hour = 0;
    s_pgc[0].playback_time.minute = 1;
    s_pgc[0].playback_time.second = 0;
    s_pgc[0].playback_time.frame_u = 0;
    s_pgc[0].program_map = s_program_map[0];
    s_pgc[0].cell_playback = s_cell_playback[0];
    s_program_map[0][0] = 1;
    s_program_map[0][1] = 2;
    s_pgc[0].audio_control[0] = 0x8000 | 0; /* AC3 position 0, active */
    s_pgc[0].subp_control[0] = 0x80000000u | 0x20; /* subp position 0x20, active */
    for (int i = 0; i < 16; i++)
        s_pgc[0].palette[i] = 0x00000000u + (uint32_t)i;
    set_cell(&s_cell_playback[0][0], 0, 0, 1, 0, 0, 100);
    set_cell(&s_cell_playback[0][1], 0, 0, 1, 0, 101, 200);

    /* wire the ifo handles */
    memset(&g_vmg_ifo, 0, sizeof(g_vmg_ifo));
    memset(&g_vts_ifo, 0, sizeof(g_vts_ifo));
    g_vmg_ifo.vmgi_mat = &s_vmgi_mat;
    g_vmg_ifo.tt_srpt = &s_tt_srpt;
    g_vts_ifo.vtsi_mat = &s_vtsi_mat;
    g_vts_ifo.vts_pgcit = &s_vts_pgcit;
    g_vts_ifo.vts_ptt_srpt = &s_vts_ptt_srpt;
}

/* Build a menu IFO: VMG with 1 menu LU / 1 PGC, VTS with 1 menu LU / 1 PGC. */
static void build_menu_ifo(void)
{
    build_title_ifo();
    memset(&s_pgci_ut, 0, sizeof(s_pgci_ut));
    memset(s_pgci_lu, 0, sizeof(s_pgci_lu));
    memset(s_menu_pgcit, 0, sizeof(s_menu_pgcit));
    memset(s_menu_pgci_srp, 0, sizeof(s_menu_pgci_srp));
    memset(s_menu_pgc, 0, sizeof(s_menu_pgc));
    memset(s_menu_program_map, 0, sizeof(s_menu_program_map));
    memset(s_menu_cell_playback, 0, sizeof(s_menu_cell_playback));

    s_pgci_ut.nr_of_lus = 1;
    s_pgci_ut.lu = s_pgci_lu;
    s_pgci_lu[0].lang_code = 0x656e;
    s_pgci_lu[0].exists = 1;
    s_pgci_lu[0].pgcit = &s_menu_pgcit[0];
    s_menu_pgcit[0].nr_of_pgci_srp = 1;
    s_menu_pgcit[0].pgci_srp = s_menu_pgci_srp[0];
    s_menu_pgci_srp[0][0].pgc = &s_menu_pgc[0][0];
    s_menu_pgc[0][0].nr_of_programs = 1;
    s_menu_pgc[0][0].nr_of_cells = 1;
    s_menu_pgc[0][0].pg_playback_mode = 0;
    s_menu_pgc[0][0].program_map = s_menu_program_map[0][0];
    s_menu_pgc[0][0].cell_playback = s_menu_cell_playback[0][0];
    s_menu_program_map[0][0][0] = 1;
    s_menu_pgc[0][0].audio_control[0] = 0x8000;
    s_menu_pgc[0][0].subp_control[0] = 0x80000000u;
    set_cell(&s_menu_cell_playback[0][0][0], 0, 0, 1, 0, 0, 50);

    /* menu audio/subp attrs (VMG menu domain) */
    s_vmgi_mat.nr_of_vmgm_audio_streams = 1;
    s_vmgi_mat.nr_of_vmgm_subp_streams = 1;
    set_audio_attr(&s_vmgi_mat.vmgm_audio_attr, 0, 0, 0, 1, 0x656e, 0, 0, 0);
    set_subp_attr(&s_vmgi_mat.vmgm_subp_attr, 0, 1, 0x656e, 0, 0);

    g_vmg_ifo.pgci_ut = &s_pgci_ut;
    g_vts_ifo.pgci_ut = &s_pgci_ut;
}

/* Reset the mock state. */
static void mock_reset(void)
{
    memset(g_events, 0, sizeof(g_events));
    g_nb_events = 0;
    g_event_idx = 0;
    memset(&g_pci, 0, sizeof(g_pci));
    memset(&g_dsi, 0, sizeof(g_dsi));
    g_has_nav = 0;
    g_current_time = 0;
    g_cur_title = 1; g_cur_ptt = 1; g_cur_pgcn = 1; g_cur_pgn = 1;
    g_cur_angle = 1; g_cur_nb_angles = 1;
    g_is_domain_vts = 1;
    g_region_mask = 0xff;
    g_chapter_times = NULL;
    g_chapter_duration = 0;
    g_nb_chapters = 0;
    g_time_search_ok = 1;
    g_angle_change_ok = 1;
    g_open_ok = 1;
    memset(g_sub, 0, sizeof(g_sub));
    g_nb_sub = 0;
    g_sub_idx = 0;
    free(g_vob);
    g_vob = NULL;
    g_vob_len = 0;
}

static void nav_push(int event, const void *data, int len)
{
    NavEvent *e = &g_events[g_nb_events++];
    e->event = event;
    e->len = len;
    if (data && len > 0)
        memcpy(e->data, data, len);
}

/* push a NAV packet event with a raw 2048-byte PCI/DSI payload */
static void nav_push_nav(uint32_t s_ptm, uint32_t e_ptm, uint32_t lbn,
                         uint32_t vobu_ea, uint32_t next_vobu)
{
    uint8_t buf[4096];
    memset(buf, 0, sizeof(buf));
    /* PCI general information starts at PCI_START_BYTE (45) */
    uint8_t *p = buf + 45;
    AV_WB32(p + 0, lbn);
    AV_WB16(p + 4, 0); /* vobu_cat */
    AV_WB16(p + 6, 0); /* zero1 */
    /* vobu_uop_ctl: 32 bits at p+8 */
    AV_WB32(p + 8, 0);
    AV_WB32(p + 12, s_ptm);
    AV_WB32(p + 16, e_ptm);
    AV_WB32(p + 20, 0); /* vobu_se_e_ptm */
    /* e_eltm 4 bytes at p+24, vobu_isrc 32 bytes at p+28 */
    /* DSI general information starts at DSI_START_BYTE (1031) */
    uint8_t *d = buf + 1031;
    AV_WB32(d + 0, 0); /* nv_pck_scr */
    AV_WB32(d + 4, lbn);
    AV_WB32(d + 8, vobu_ea);
    AV_WB32(d + 12, 0);
    AV_WB32(d + 16, 0);
    AV_WB32(d + 20, 0);
    AV_WB16(d + 24, 0); /* vobu_vob_idn */
    d[26] = 0;          /* zero1 */
    d[27] = 0;          /* vobu_c_idn */
    /* c_eltm 4 bytes at d+28; sml_pbi (148 bytes) at d+32; sml_agli
     * (54 bytes) at d+180; vobu_sri at d+234: next_video, fwda[19],
     * next_vobu, ... */
    uint8_t *sri = d + 234;
    AV_WB32(sri + 0, 0); /* next_video */
    /* fwda[19] = 76 bytes */
    AV_WB32(sri + 4 + 76, next_vobu);
    nav_push(7, buf, 2048);
}

static void sub_push(int stream_index, int64_t pts, int64_t dts, int flags,
                     const void *data, int size)
{
    SubPacket *sp = &g_sub[g_nb_sub++];
    sp->stream_index = stream_index;
    sp->pts = pts;
    sp->dts = dts;
    sp->flags = flags;
    sp->size = size;
    if (data && size > 0)
        memcpy(sp->data, data, size);
}

/* ==================================================================== */
/* context helpers                                                       */
/* ==================================================================== */

static void ctx_init(AVFormatContext *s, DVDVideoDemuxContext *c)
{
    memset(s, 0, sizeof(*s));
    memset(c, 0, sizeof(*c));
    s->priv_data = c;
    s->url = (char *)"mock://dvd";
    /* avformat_new_stream() rejects nb_streams >= max_streams; the real
     * avformat_alloc_context() defaults this to a large value. */
    s->max_streams = 1000;
    c->opt_angle = 1;
    c->opt_chapter_end = 0;
    c->opt_chapter_start = 1;
    c->opt_menu = 0;
    c->opt_menu_lu = 1;
    c->opt_menu_vts = 1;
    c->opt_pg = 1;
    c->opt_pgc = 0;
    c->opt_preindex = 0;
    c->opt_region = 0;
    c->opt_title = 1;
    c->opt_trim = 1;
}

/* ==================================================================== */
/* tests                                                                 */
/* ==================================================================== */

static void test_options(void)
{
    printf("== OPTIONS ==\n");
    for (int i = 0; dvdvideo_options[i].name; i++) {
        const AVOption *o = &dvdvideo_options[i];
        printf("OPT %s type %d default %" PRId64 " min %g max %g flags 0x%x offset %d\n",
               o->name, o->type, o->default_val.i64, o->min, o->max, o->flags, o->offset);
    }
    printf("CLASS %s\n", dvdvideo_class.class_name);
    printf("IFMT name %s long_name %s flags 0x%x priv_data_size %d flags_internal 0x%x\n",
           ff_dvdvideo_demuxer.p.name, ff_dvdvideo_demuxer.p.long_name,
           ff_dvdvideo_demuxer.p.flags, ff_dvdvideo_demuxer.priv_data_size,
           ff_dvdvideo_demuxer.flags_internal);
}

static void test_analyze(void)
{
    printf("== ANALYZE ==\n");
    DVDVideoVTSVideoStreamEntry ve;
    DVDVideoPGCAudioStreamEntry ae;
    DVDVideoPGCSubtitleStreamEntry se;
    video_attr_t va;
    audio_attr_t aa;
    subp_attr_t sa;
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);

    /* video: all picture sizes, both formats */
    for (int vf = 0; vf < 2; vf++) {
        for (int ps = 0; ps < 4; ps++) {
            memset(&ve, 0, sizeof(ve));
            set_video_attr(&va, 0, vf, 0, 0, ps);
            int ret = dvdvideo_video_stream_analyze(&s, va, &ve);
            printf("ANALYZE_VIDEO vf %d ps %d ret %d", vf, ps, ret);
            if (ret >= 0)
                printf(" startcode 0x%x codec %d %dx%d dar %d/%d fps %d/%d",
                       ve.startcode, ve.codec_id, ve.width, ve.height,
                       ve.dar.num, ve.dar.den, ve.framerate.num, ve.framerate.den);
            printf("\n");
        }
    }
    /* video: invalid picture size */
    memset(&ve, 0, sizeof(ve));
    set_video_attr(&va, 0, 0, 0, 0, 4);
    printf("ANALYZE_VIDEO bad ret %d\n", dvdvideo_video_stream_analyze(&s, va, &ve));

    /* audio: all formats */
    for (int af = 0; af < 8; af++) {
        for (int q = 0; q < 3; q++) {
            memset(&ae, 0, sizeof(ae));
            set_audio_attr(&aa, af, q, 0, 1, 0x656e, 0, 0, 0);
            int ret = dvdvideo_audio_stream_analyze(&s, aa, 0x8000, &ae);
            printf("ANALYZE_AUDIO af %d q %d ret %d", af, q, ret);
            if (ret >= 0)
                printf(" startcode 0x%x codec %d fmt %d rate %d depth %d ch %d layout %d disp 0x%x lang %s",
                       ae.startcode, ae.codec_id, ae.sample_fmt, ae.sample_rate,
                       ae.bit_depth, ae.nb_channels, ae.ch_layout.order,
                       ae.disposition, ae.lang_iso ? ae.lang_iso : "(null)");
            printf("\n");
        }
    }
    /* audio: karaoke + visual impaired + comment dispositions */
    memset(&ae, 0, sizeof(ae));
    set_audio_attr(&aa, 0, 0, 0, 5, 0x6672, 0, 2, 1);
    printf("ANALYZE_AUDIO disp ret %d", dvdvideo_audio_stream_analyze(&s, aa, 0x8000, &ae));
    printf(" disp 0x%x\n", ae.disposition);
    memset(&ae, 0, sizeof(ae));
    set_audio_attr(&aa, 0, 0, 0, 1, 0x656e, 0, 3, 0);
    printf("ANALYZE_AUDIO disp2 ret %d", dvdvideo_audio_stream_analyze(&s, aa, 0x8000, &ae));
    printf(" disp 0x%x\n", ae.disposition);
    /* audio: invalid (no codec) */
    memset(&ae, 0, sizeof(ae));
    set_audio_attr(&aa, 1, 0, 0, 1, 0x656e, 0, 0, 0);
    printf("ANALYZE_AUDIO bad ret %d\n", dvdvideo_audio_stream_analyze(&s, aa, 0x8000, &ae));

    /* subp: forced + clut conversion */
    memset(&se, 0, sizeof(se));
    set_subp_attr(&sa, 0, 1, 0x656e, 9, 0);
    c.play_state.pgc = &s_pgc[0];
    for (int i = 0; i < 16; i++)
        s_pgc[0].palette[i] = 0x00000000u + (uint32_t)(i * 0x111111);
    int ret = dvdvideo_subp_stream_analyze(&s, 0x20, sa, &se);
    printf("ANALYZE_SUBP ret %d startcode 0x%x disp 0x%x lang %s clut", ret, se.startcode,
           se.disposition, se.lang_iso ? se.lang_iso : "(null)");
    for (int i = 0; i < 16; i++)
        printf(" %08x", se.clut[i]);
    printf("\n");
}

static void test_promising(void)
{
    printf("== PROMISING ==\n");
    /* is_cell_promising reads pgc->cell_playback[celln-1] */
    pgc_t pgc;
    cell_playback_t cells[3];
    memset(&pgc, 0, sizeof(pgc));
    pgc.nr_of_cells = 3;
    pgc.cell_playback = cells;
    for (int h = 0; h < 2; h++) {
        for (int m = 0; m < 2; m++) {
            for (int sec = 0; sec < 2; sec++) {
                set_cell(&cells[0], h, m, sec, 0, 0, 0);
                printf("PROMISE_CELL %d %d %d -> %d\n", h, m, sec,
                       dvdvideo_is_cell_promising(NULL, &pgc, 1));
            }
        }
    }
    set_cell(&cells[0], 0, 0, 0, 0, 0, 0);
    set_cell(&cells[1], 0, 0, 0, 0, 0, 0);
    set_cell(&cells[2], 0, 0, 1, 0, 0, 0);
    printf("PROMISE_PGC all-zero -> %d\n", dvdvideo_is_pgc_promising(NULL, &pgc));
    set_cell(&cells[0], 0, 1, 0, 0, 0, 0);
    printf("PROMISE_PGC minute -> %d\n", dvdvideo_is_pgc_promising(NULL, &pgc));
    set_cell(&cells[0], 0, 0, 0, 0, 0, 0);
    set_cell(&cells[1], 1, 0, 0, 0, 0, 0);
    printf("PROMISE_PGC hour -> %d\n", dvdvideo_is_pgc_promising(NULL, &pgc));
}

static void test_play_next_ps_block(void)
{
    printf("== PLAY_NEXT_PS_BLOCK ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();

    c.opt_title = 1;
    c.opt_angle = 1;
    c.opt_chapter_start = 1;
    c.opt_chapter_end = 0;
    c.opt_trim = 1;
    c.nb_angles = 1;
    c.vmg_ifo = &g_vmg_ifo;
    c.vts_ifo = &g_vts_ifo;

    /* chapter times for dvdnav_describe_title_chapters */
    static uint64_t times[3] = { 0, 90000, 180000 };
    g_chapter_times = times;
    g_chapter_duration = 270000;
    g_nb_chapters = 3;

    /* event script */
    {
        dvdnav_vts_change_event_t vts;
        memset(&vts, 0, sizeof(vts));
        vts.old_vtsN = 0; vts.old_domain = DVD_DOMAIN_FirstPlay;
        vts.new_vtsN = 1; vts.new_domain = DVD_DOMAIN_VTSTitle;
        nav_push(5, &vts, sizeof(vts));
    }
    {
        dvdnav_cell_change_event_t cell;
        memset(&cell, 0, sizeof(cell));
        cell.cellN = 1; cell.pgN = 1;
        nav_push(6, &cell, sizeof(cell));
    }
    static uint8_t block0[2048], block1[2048], block2[2048], block3[2048];
    memset(block0, 0x11, sizeof(block0));
    memset(block1, 0x22, sizeof(block1));
    memset(block2, 0x33, sizeof(block2));
    memset(block3, 0x44, sizeof(block3));
    nav_push_nav(0, 90000, 0, 100, 1);
    nav_push(0, block0, 2048);
    nav_push(0, block1, 2048);
    nav_push_nav(90000, 180000, 1, 200, 2);
    nav_push(0, block2, 2048);
    {
        dvdnav_cell_change_event_t cell;
        memset(&cell, 0, sizeof(cell));
        cell.cellN = 2; cell.pgN = 2;
        nav_push(6, &cell, sizeof(cell));
    }
    nav_push_nav(180000, 270000, 2, 300, 0x3fffffff);
    nav_push(0, block3, 2048);
    nav_push(8, NULL, 0); /* STOP */

    if (dvdvideo_play_open(&s, &c.play_state) < 0) {
        printf("PBP play_open failed\n");
        return;
    }
    uint8_t buf[DVDVIDEO_BLOCK_SIZE];
    for (int i = 0; i < 64; i++) {
        int is_nav = 0;
        int ret = dvdvideo_play_next_ps_block(&s, &c.play_state, buf,
                                              DVDVIDEO_BLOCK_SIZE, &is_nav);
        printf("PBP %d ret %d nav %d", i, ret, is_nav);
        if (is_nav) {
            printf(" s_ptm %u e_ptm %u dur %u discont %d offset %" PRId64
                   " nav_pts %" PRId64 " celln %d pgn %d ptt %d in_pgc %d in_ps %d in_vts %d",
                   g_pci.pci_gi.vobu_s_ptm, g_pci.pci_gi.vobu_e_ptm,
                   c.play_state.vobu_duration, c.play_state.ptm_discont,
                   c.play_state.ptm_offset, c.play_state.nav_pts,
                   c.play_state.celln, c.play_state.pgn, c.play_state.ptt,
                   c.play_state.in_pgc, c.play_state.in_ps, c.play_state.in_vts);
        } else if (ret > 0) {
            printf(" block");
            dump_hex(buf, 8);
        }
        printf("\n");
        if (ret < 0)
            break;
    }
    dvdvideo_play_close(&s, &c.play_state);
}

static void test_menu_next_ps_block(void)
{
    printf("== MENU_NEXT_PS_BLOCK ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);
    build_menu_ifo();
    mock_reset();

    c.opt_menu = 1;
    c.opt_menu_vts = 0;
    c.opt_menu_lu = 1;
    c.opt_pgc = 1;
    c.opt_pg = 1;
    c.vmg_ifo = &g_vmg_ifo;
    c.vts_ifo = &g_vts_ifo;

    /* VOB image: 4 blocks; block 0 is a NAV packet, blocks 1..3 are data.
     * malloc'd because mock_reset() free()s g_vob. */
    uint8_t *vob = malloc(4 * 2048);
    memset(vob, 0, 4 * 2048);
    /* NAV packet in block 0.  The demuxer rejects a PES private_stream_1
     * header (00 00 01 BF) at PCI_START_BYTE-4 / DSI_START_BYTE-4 and
     * requires read_buf[44]==0x00 / read_buf[1030]==0x01. */
    uint8_t *nav = vob;
    nav[PCI_START_BYTE - 1] = 0x00;
    nav[DSI_START_BYTE - 1] = 0x01;
    uint8_t *p = nav + PCI_START_BYTE;
    AV_WB32(p + 0, 0);      /* nv_pck_lbn */
    AV_WB32(p + 12, 1);     /* vobu_s_ptm (must be non-zero) */
    AV_WB32(p + 16, 90000); /* vobu_e_ptm */
    uint8_t *d = nav + DSI_START_BYTE;
    AV_WB32(d + 0, 0);      /* nv_pck_scr */
    AV_WB32(d + 4, 0);      /* nv_pck_lbn */
    AV_WB32(d + 8, 3);      /* vobu_ea = 3 blocks */
    uint8_t *sri = d + 234;
    AV_WB32(sri + 0, 0);    /* next_video */
    AV_WB32(sri + 4 + 76, 0x3fffffff); /* next_vobu = SRI_END_OF_CELL */
    for (int i = 1; i < 4; i++)
        memcpy(vob + i * 2048, "DATA", 4);
    g_vob = vob;
    g_vob_len = 4 * 2048;

    if (dvdvideo_menu_open(&s, &c.play_state) < 0) {
        printf("MBP menu_open failed\n");
        return;
    }
    uint8_t buf[DVDVIDEO_BLOCK_SIZE];
    for (int i = 0; i < 16; i++) {
        int is_nav = 0;
        int ret = dvdvideo_menu_next_ps_block(&s, &c.play_state, buf,
                                              DVDVIDEO_BLOCK_SIZE, &is_nav);
        printf("MBP %d ret %d nav %d", i, ret, is_nav);
        if (is_nav) {
            /* menu mode parses the PCI into a local; the state carries the
             * end PTM and duration, so print those (s_ptm = e_ptm - dur). */
            printf(" e_ptm %u dur %u discont %d offset %" PRId64
                   " celln %d in_pgc %d in_ps %d",
                   c.play_state.vobu_e_ptm,
                   c.play_state.vobu_duration, c.play_state.ptm_discont,
                   c.play_state.ptm_offset, c.play_state.celln,
                   c.play_state.in_pgc, c.play_state.in_ps);
        } else if (ret > 0) {
            printf(" block");
            dump_hex(buf, 8);
        }
        printf("\n");
        if (ret < 0)
            break;
    }
    dvdvideo_menu_close(&s, &c.play_state);
}

static void dump_streams(AVFormatContext *s)
{
    printf("NSTREAMS %u\n", s->nb_streams);
    for (unsigned i = 0; i < s->nb_streams; i++) {
        AVStream *st = s->streams[i];
        printf("STREAM %u id 0x%x codec_type %d codec_id %d width %d height %d"
               " format %d sample_rate %d bpcs %d bprs %d ch_nb %d ch_order %d"
               " disp 0x%x time_base %d/%d pts_wrap %d avg %d/%d r %d/%d dar %d/%d ch_mask 0x%" PRIx64,
               i, st->id, st->codecpar->codec_type, st->codecpar->codec_id,
               st->codecpar->width, st->codecpar->height,
               st->codecpar->format, st->codecpar->sample_rate,
               st->codecpar->bits_per_coded_sample, st->codecpar->bits_per_raw_sample,
               st->codecpar->ch_layout.nb_channels, st->codecpar->ch_layout.order,
               st->disposition, st->time_base.num, st->time_base.den,
               st->pts_wrap_bits, st->avg_frame_rate.num, st->avg_frame_rate.den,
               st->r_frame_rate.num, st->r_frame_rate.den,
               st->sample_aspect_ratio.num, st->sample_aspect_ratio.den,
               st->codecpar->ch_layout.u.mask);
        /* metadata */
        int nm = 0;
        const AVDictionaryEntry *e = NULL;
        while ((e = av_dict_get(st->metadata, "", e, AV_DICT_IGNORE_SUFFIX)))
            nm++;
        printf(" nmeta %d", nm);
        e = NULL;
        while ((e = av_dict_get(st->metadata, "", e, AV_DICT_IGNORE_SUFFIX)))
            printf(" meta[%s=%s]", e->key, e->value);
        printf("\n");
    }
}

static void test_read_header_title(void)
{
    printf("== READ_HEADER_TITLE ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();

    static uint64_t times[3] = { 0, 90000, 180000 };
    g_chapter_times = times;
    g_chapter_duration = 270000;
    g_nb_chapters = 3;

    int ret = dvdvideo_read_header(&s);
    printf("HEADER ret %d\n", ret);
    if (ret >= 0) {
        dump_streams(&s);
        printf("NCHAPTERS %u\n", s.nb_chapters);
        for (unsigned i = 0; i < s.nb_chapters; i++) {
            AVChapter *ch = s.chapters[i];
            printf("CHAPTER %u id %" PRId64 " time_base %d/%d start %" PRId64 " end %" PRId64 "\n",
                   i, ch->id, ch->time_base.num, ch->time_base.den, ch->start, ch->end);
        }
        printf("DURATION %" PRId64 "\n", s.duration);
    }
    dvdvideo_close(&s);
}

static void test_read_header_menu(void)
{
    printf("== READ_HEADER_MENU ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);
    build_menu_ifo();
    mock_reset();

    c.opt_menu = 1;
    c.opt_menu_vts = 0;
    c.opt_menu_lu = 1;
    c.opt_pgc = 1;
    c.opt_pg = 1;

    int ret = dvdvideo_read_header(&s);
    printf("HEADER ret %d\n", ret);
    if (ret >= 0) {
        dump_streams(&s);
        printf("DURATION %" PRId64 "\n", s.duration);
    }
    dvdvideo_close(&s);
}

static void test_read_packet(void)
{
    printf("== READ_PACKET ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();

    static uint64_t times[3] = { 0, 90000, 180000 };
    g_chapter_times = times;
    g_chapter_duration = 270000;
    g_nb_chapters = 3;

    int ret = dvdvideo_read_header(&s);
    printf("HEADER ret %d\n", ret);
    if (ret < 0)
        return;

    /* sub-demux streams as the MPEG-PS demuxer would create them */
    static AVFormatContext sub_ctx;
    static AVStream sub_streams[4];
    static AVStream *sub_stream_ptrs[4];
    static AVCodecParameters sub_par[4];
    memset(&sub_ctx, 0, sizeof(sub_ctx));
    memset(sub_streams, 0, sizeof(sub_streams));
    memset(sub_par, 0, sizeof(sub_par));
    sub_ctx.nb_streams = 4;
    sub_ctx.streams = sub_stream_ptrs;
    for (int i = 0; i < 4; i++) {
        sub_streams[i].index = i;
        sub_streams[i].codecpar = &sub_par[i];
        sub_stream_ptrs[i] = &sub_streams[i];
    }
    sub_streams[0].id = 0x1e0;
    sub_par[0].codec_type = AVMEDIA_TYPE_VIDEO;
    sub_par[0].codec_id = AV_CODEC_ID_MPEG2VIDEO;
    sub_streams[1].id = 0x80;
    sub_par[1].codec_type = AVMEDIA_TYPE_AUDIO;
    sub_par[1].codec_id = AV_CODEC_ID_AC3;
    sub_streams[2].id = 0x20;
    sub_par[2].codec_type = AVMEDIA_TYPE_SUBTITLE;
    sub_par[2].codec_id = AV_CODEC_ID_DVD_SUBTITLE;
    sub_streams[3].id = 0x88; /* DTS: no parent stream, so unmapped */
    sub_par[3].codec_type = AVMEDIA_TYPE_AUDIO;
    sub_par[3].codec_id = AV_CODEC_ID_DTS;
    c.mpeg_ctx = &sub_ctx;

    /* scripted sub-demux packets */
    static const uint8_t vid0[16] = { 0x00,0x00,0x01,0x00, 0x00,0x00,0x01,0x00,
                                      0x00,0x00,0x01,0x00, 0x00,0x00,0x01,0x00 };
    static const uint8_t ac3[128] = {
        0x0b,0x77,0x00,0x00,0x00,0x40, /* fscod=0 frmsizecod=0 -> 128 bytes */
    };
    static const uint8_t spu[8] = { 0x00,0x00,0x01,0xbd, 0x00,0x00,0x00,0x00 };
    sub_push(0, 0, 0, AV_PKT_FLAG_KEY, vid0, sizeof(vid0));
    sub_push(1, 0, 0, 0, ac3, sizeof(ac3));
    sub_push(2, 0, 0, 0, spu, sizeof(spu));
    sub_push(0, 90000, 90000, AV_PKT_FLAG_KEY, vid0, sizeof(vid0));
    sub_push(1, 90000, 90000, 0, ac3, sizeof(ac3));
    sub_push(0, 180000, 180000, AV_PKT_FLAG_KEY, vid0, sizeof(vid0));
    /* a non-key video packet first (should be discarded until play_started) */
    sub_push(0, 270000, 270000, 0, vid0, sizeof(vid0));
    /* an AC3 packet with a wrong size (should be discarded) */
    sub_push(1, 270000, 270000, 0, ac3, 100);
    /* an unmapped stream (should be discarded) */
    sub_push(3, 270000, 270000, 0, vid0, sizeof(vid0));

    AVPacket pkt;
    for (int i = 0; i < 64; i++) {
        memset(&pkt, 0, sizeof(pkt));
        ret = dvdvideo_read_packet(&s, &pkt);
        printf("PKT %d ret %d", i, ret);
        if (ret >= 0) {
            printf(" stream_index %d pts %" PRId64 " dts %" PRId64 " size %d flags 0x%x data ",
                   pkt.stream_index, pkt.pts, pkt.dts, pkt.size, pkt.flags);
            dump_hex(pkt.data, pkt.size < 16 ? pkt.size : 16);
            av_packet_unref(&pkt);
        }
        printf("\n");
        if (ret == FFERROR_REDO)
            continue; /* the caller (av_read_frame) retries */
        if (ret < 0)
            break;
    }
    dvdvideo_close(&s);
}

static void test_read_seek(void)
{
    printf("== READ_SEEK ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();

    static uint64_t times[3] = { 0, 90000, 180000 };
    g_chapter_times = times;
    g_chapter_duration = 270000;
    g_nb_chapters = 3;

    int ret = dvdvideo_read_header(&s);
    printf("HEADER ret %d\n", ret);
    if (ret < 0)
        return;

    /* the seek path reads the current NAV PCI/DSI from dvdnav */
    g_has_nav = 1;
    memset(&g_pci, 0, sizeof(g_pci));
    memset(&g_dsi, 0, sizeof(g_dsi));
    g_pci.pci_gi.vobu_s_ptm = 90000;
    g_pci.pci_gi.vobu_e_ptm = 180000;

    /* seek to 90000 (1s) */
    ret = dvdvideo_read_seek(&s, -1, 90000, 0);
    printf("SEEK 0 ret %d nav_pts %" PRId64 " ptm_offset %" PRId64
           " in_pgc %d in_ps %d is_seeking %d nb_vobu_skip %d play_started %d"
           " pts_offset %" PRId64 " first_pts %" PRId64 " subdemux_reset %d\n",
           ret, c.play_state.nav_pts, c.play_state.ptm_offset,
           c.play_state.in_pgc, c.play_state.in_ps, c.play_state.is_seeking,
           c.play_state.nb_vobu_skip, c.play_started, c.pts_offset,
           c.first_pts, c.subdemux_reset);
    /* seek with BYTE flag (ENOSYS) */
    ret = dvdvideo_read_seek(&s, -1, 90000, AVSEEK_FLAG_BYTE);
    printf("SEEK 1 ret %d\n", ret);
    /* seek out of range (EINVAL) */
    ret = dvdvideo_read_seek(&s, -1, -1, 0);
    printf("SEEK 2 ret %d\n", ret);
    /* seek with menu (PATCHWELCOME) */
    c.opt_menu = 1;
    ret = dvdvideo_read_seek(&s, -1, 90000, 0);
    printf("SEEK 3 ret %d\n", ret);
    c.opt_menu = 0;
    /* seek with chapter_start > 1 (PATCHWELCOME) */
    c.opt_chapter_start = 2;
    ret = dvdvideo_read_seek(&s, -1, 90000, 0);
    printf("SEEK 4 ret %d\n", ret);
    c.opt_chapter_start = 1;
    /* failed time_search */
    g_time_search_ok = 0;
    ret = dvdvideo_read_seek(&s, -1, 90000, 0);
    printf("SEEK 5 ret %d\n", ret);
    g_time_search_ok = 1;
    /* multi-angle: nb_vobu_skip = 3 */
    c.nb_angles = 2;
    ret = dvdvideo_read_seek(&s, -1, 90000, 0);
    printf("SEEK 6 ret %d nb_vobu_skip %d\n", ret, c.play_state.nb_vobu_skip);
    c.nb_angles = 1;
    dvdvideo_close(&s);
}

static void test_chapters_preindex(void)
{
    printf("== CHAPTERS_PREINDEX ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();

    c.opt_preindex = 1;
    c.opt_title = 1;
    c.opt_angle = 1;
    c.opt_chapter_start = 1;
    c.opt_chapter_end = 0;
    c.nb_angles = 1;
    c.vmg_ifo = &g_vmg_ifo;
    c.vts_ifo = &g_vts_ifo;

    static uint64_t ptimes[3] = { 0, 90000, 180000 };
    g_chapter_times = ptimes;
    g_chapter_duration = 270000;
    g_nb_chapters = 3;

    /* event script: two cells, NAV packets at each VOBU */
    {
        dvdnav_vts_change_event_t vts;
        memset(&vts, 0, sizeof(vts));
        vts.new_vtsN = 1; vts.new_domain = DVD_DOMAIN_VTSTitle;
        nav_push(5, &vts, sizeof(vts));
    }
    {
        dvdnav_cell_change_event_t cell;
        memset(&cell, 0, sizeof(cell));
        cell.cellN = 1; cell.pgN = 1;
        nav_push(6, &cell, sizeof(cell));
    }
    static uint8_t pblock[2048];
    memset(pblock, 0x5a, sizeof(pblock));
    nav_push_nav(0, 90000, 0, 100, 1);
    nav_push(0, pblock, 2048);
    nav_push_nav(90000, 180000, 1, 200, 2);
    nav_push(0, pblock, 2048);
    {
        dvdnav_cell_change_event_t cell;
        memset(&cell, 0, sizeof(cell));
        cell.cellN = 2; cell.pgN = 2;
        nav_push(6, &cell, sizeof(cell));
    }
    nav_push_nav(180000, 270000, 2, 300, 0x3fffffff);
    nav_push(0, pblock, 2048);
    nav_push(8, NULL, 0);

    int ret = dvdvideo_chapters_setup_preindex(&s);
    printf("PREINDEX ret %d\n", ret);
    printf("NCHAPTERS %u\n", s.nb_chapters);
    for (unsigned i = 0; i < s.nb_chapters; i++) {
        AVChapter *ch = s.chapters[i];
        printf("CHAPTER %u id %" PRId64 " time_base %d/%d start %" PRId64 " end %" PRId64 "\n",
               i, ch->id, ch->time_base.num, ch->time_base.den, ch->start, ch->end);
    }
    printf("DURATION %" PRId64 "\n", s.duration);
    dvdvideo_close(&s);
}

static void test_error_cases(void)
{
    printf("== ERROR_CASES ==\n");
    AVFormatContext s;
    DVDVideoDemuxContext c;
    int ret;

    /* title not found */
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();
    c.opt_title = 5;
    printf("ERR title ret %d\n", dvdvideo_read_header(&s));
    dvdvideo_close(&s);

    /* angle not found */
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();
    c.opt_angle = 5;
    printf("ERR angle ret %d\n", dvdvideo_read_header(&s));
    dvdvideo_close(&s);

    /* chapter range invalid */
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();
    c.opt_chapter_start = 5;
    printf("ERR chapter ret %d\n", dvdvideo_read_header(&s));
    dvdvideo_close(&s);

    /* menu without pgc */
    ctx_init(&s, &c);
    build_menu_ifo();
    mock_reset();
    c.opt_menu = 1;
    c.opt_pgc = 0;
    printf("ERR menu_nopgc ret %d\n", dvdvideo_read_header(&s));
    dvdvideo_close(&s);

    /* menu with region */
    ctx_init(&s, &c);
    build_menu_ifo();
    mock_reset();
    c.opt_menu = 1;
    c.opt_pgc = 1;
    c.opt_region = 1;
    printf("ERR menu_region ret %d\n", dvdvideo_read_header(&s));
    dvdvideo_close(&s);

    /* pgc + chapter incompatible */
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();
    c.opt_pgc = 1;
    c.opt_chapter_start = 2;
    printf("ERR pgc_chapter ret %d\n", dvdvideo_read_header(&s));
    dvdvideo_close(&s);

    /* chapter_end != 0 && chapter_start > chapter_end */
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();
    c.opt_chapter_start = 3;
    c.opt_chapter_end = 2;
    printf("ERR chapter_range ret %d\n", dvdvideo_read_header(&s));
    dvdvideo_close(&s);

    /* default title */
    ctx_init(&s, &c);
    build_title_ifo();
    mock_reset();
    static uint64_t times[3] = { 0, 90000, 180000 };
    g_chapter_times = times;
    g_chapter_duration = 270000;
    g_nb_chapters = 3;
    c.opt_title = 0;
    ret = dvdvideo_read_header(&s);
    printf("ERR default_title ret %d opt_title %d\n", ret, c.opt_title);
    dvdvideo_close(&s);
}

#include <execinfo.h>
#include <signal.h>
#include <unistd.h>

static void abort_handler(int sig)
{
    void *bt[64];
    int n = backtrace(bt, 64);
    fprintf(stderr, "SIGNAL %d backtrace:\n", sig);
    backtrace_symbols_fd(bt, n, 2);
    _exit(128 + sig);
}

int main(void)
{
    signal(SIGABRT, abort_handler);
    signal(SIGSEGV, abort_handler);
    test_options();
    test_analyze();
    test_promising();
    test_play_next_ps_block();
    test_menu_next_ps_block();
    test_read_header_title();
    test_read_header_menu();
    test_read_packet();
    test_read_seek();
    test_chapters_preindex();
    test_error_cases();
    printf("DONE\n");
    return 0;
}
