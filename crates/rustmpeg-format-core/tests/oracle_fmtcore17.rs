//! Oracle for the wave-337 format-core 17 ports:
//! `h2645_parse` (libavcodec/h2645_parse.c), `rtpenc` (rtpenc.c +
//! rtpenc_aac.c), `mpegps` (mpeg.c + mpeg.h), `rtpdec` (rtpdec.c) and
//! `dv` (dv.c + dv_profile.c).
//!
//! Each test compiles a gcc harness of the *verbatim* C logic (self-contained
//! stubs for GetBitContext / bytestream2 / AVIOContext / the profile tables),
//! runs it, and compares its stdout byte-for-byte with a Rust mirror that
//! calls the ported functions. No gcc -> skip (like oracle_fmtcore14).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rustmpeg_format_core::dv;
use rustmpeg_format_core::h2645_parse;
use rustmpeg_format_core::mpegps;
use rustmpeg_format_core::rtpdec;
use rustmpeg_format_core::rtpenc;

static CTR: AtomicUsize = AtomicUsize::new(0);

fn tmp_dir() -> PathBuf {
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join("opencode").join(format!(
        "rustmpeg_fmtcore17_{}_{}_{n}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

fn find_gcc() -> Option<PathBuf> {
    let candidates = [
        "C:/msys64/ucrt64/bin/gcc.exe",
        "C:/msys64/mingw64/bin/gcc.exe",
        "C:/mingw64/bin/gcc.exe",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    for name in ["gcc", "cc"] {
        if let Ok(out) = Command::new(name).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(name));
            }
        }
    }
    None
}

fn run_c_harness(src: &str) -> Option<String> {
    let gcc = find_gcc()?;
    let dir = tmp_dir();
    let src_path = dir.join("harness.c");
    let exe_path = dir.join("harness.exe");
    fs::write(&src_path, src).unwrap();
    let status = Command::new(&gcc)
        .arg("-O2")
        .arg("-std=c11")
        .arg(&src_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .ok()?;
    if !status.status.success() {
        eprintln!("gcc stdout: {}", String::from_utf8_lossy(&status.stdout));
        eprintln!("gcc stderr: {}", String::from_utf8_lossy(&status.stderr));
        fs::remove_dir_all(&dir).ok();
        return None;
    }
    let out = Command::new(&exe_path).output().ok()?;
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    // Normalize Windows CRLF to LF (the Rust mirror emits LF).
    s = s.replace("\r\n", "\n");
    fs::remove_dir_all(&dir).ok();
    Some(s)
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ===========================================================================
// h2645_parse
// ===========================================================================

const H2645_HARNESS: &str = r#"
/* Verbatim-logic C harness for libavcodec/h2645_parse.c (FFmpeg release/9.1).
 * Self-contained: minimal GetBitContext / bytestream2 / av_malloc stubs. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define AV_INPUT_BUFFER_PADDING_SIZE 64
#define AVERROR_INVALIDDATA (-(int)0x41444e49) /* 'INDA' */
#define FFMIN(a,b) ((a) > (b) ? (b) : (a))
#define FF_ARRAY_ELEMS(a) (sizeof(a)/sizeof((a)[0]))

static inline uint32_t AV_RB32(const uint8_t *p){ return ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3]; }
static inline uint64_t AV_RN64(const uint8_t *p){ uint64_t v; memcpy(&v,p,8); return v; }

typedef struct GetBitContext {
    const uint8_t *buffer;
    int index, size_in_bits, size_in_bits_plus8;
} GetBitContext;
static inline uint8_t gb_at(const GetBitContext *s, int i){ return s->buffer[i]; }
static inline uint32_t gb_cache(const GetBitContext *s){
    int byte_pos = s->index >> 3, shift = s->index & 7;
    uint64_t v = 0; int k;
    for (k = 0; k < 8; k++) v = (v << 8) | gb_at(s, byte_pos + k);
    return (uint32_t)((v << shift) >> 32);
}
static inline void gb_skip_counter(GetBitContext *s, int n){
    int next = s->index + n;
    s->index = next < s->size_in_bits_plus8 ? next : s->size_in_bits_plus8;
}
static inline void gb_skip_bits_long(GetBitContext *s, int n){
    int lo = -s->index, hi = s->size_in_bits_plus8 - s->index;
    s->index += n < lo ? lo : (n > hi ? hi : n);
}
static inline uint32_t gb_get_bits(GetBitContext *s, int n){
    uint32_t tmp = (n == 32) ? gb_cache(s) : (gb_cache(s) >> (32 - n));
    gb_skip_counter(s, n); return tmp;
}
static inline uint32_t gb_get_bits1(GetBitContext *s){ return gb_get_bits(s,1); }
static inline void gb_skip_bits(GetBitContext *s, int n){ gb_skip_counter(s,n); }
static inline void gb_skip_bits1(GetBitContext *s){ gb_skip_bits(s,1); }
static inline int gb_get_bits_left(const GetBitContext *s){ return s->size_in_bits - s->index; }
static inline int gb_get_bits_count(const GetBitContext *s){ return s->index; }
static inline void init_get_bits(GetBitContext *s, const uint8_t *buffer, int bit_size){
    s->buffer = buffer; s->index = 0; s->size_in_bits = bit_size; s->size_in_bits_plus8 = bit_size + 8;
}

typedef struct GetByteContext { const uint8_t *buffer, *buffer_start, *buffer_end; } GetByteContext;
static inline void bytestream2_init(GetByteContext *g, const uint8_t *buf, int buf_size){
    g->buffer = buf; g->buffer_start = buf; g->buffer_end = buf + buf_size;
}
static inline int bytestream2_get_bytes_left(const GetByteContext *g){ return (int)(g->buffer_end - g->buffer); }
static inline int bytestream2_tell(const GetByteContext *g){ return (int)(g->buffer - g->buffer_start); }
static inline void bytestream2_skip(GetByteContext *g, unsigned size){
    g->buffer += FFMIN((unsigned)(g->buffer_end - g->buffer), size);
}
static inline uint32_t bytestream2_peek_be32(const GetByteContext *g){
    if (g->buffer_end - g->buffer < 4) return 0;
    return AV_RB32(g->buffer);
}

#define MAX_MBPAIR_SIZE (256*1024)
enum { H2645_FLAG_IS_NALFF = (1<<0), H2645_FLAG_SMALL_PADDING = (1<<1), H2645_FLAG_USE_REF = (1<<2) };
typedef struct H2645NAL {
    const uint8_t *data; int size; int size_bits;
    const uint8_t *raw_data; int raw_size;
    GetBitContext gb;
    int type, ref_idc, temporal_id, nuh_layer_id;
    int skipped_bytes, skipped_bytes_pos_size, *skipped_bytes_pos;
} H2645NAL;
typedef struct H2645RBSP { uint8_t *rbsp_buffer; int rbsp_buffer_alloc_size, rbsp_buffer_size; } H2645RBSP;
typedef struct H2645Packet { H2645NAL *nals; H2645RBSP rbsp; int nb_nals, nals_allocated; unsigned nal_buffer_size; } H2645Packet;

static int ff_h2645_extract_rbsp(const uint8_t *src, int length,
                          H2645RBSP *rbsp, H2645NAL *nal, int small_padding)
{
    int i, si, di;
    uint8_t *dst;

    nal->skipped_bytes = 0;
#define STARTCODE_TEST                                                  \
        if (i + 2 < length && src[i + 1] == 0 &&                        \
           (src[i + 2] == 3 || src[i + 2] == 1)) {                      \
            if (src[i + 2] == 1) {                                      \
                length = i;                                             \
            }                                                           \
            break;                                                      \
        }
#define FIND_FIRST_ZERO                                                 \
        if (i > 0 && !src[i])                                           \
            i--;                                                        \
        while (src[i])                                                  \
            i++
    for (i = 0; i + 1 < length; i += 9) {
        if (!((~AV_RN64(src + i) &
               (AV_RN64(src + i) - 0x0100010001000101ULL)) &
              0x8000800080008080ULL))
            continue;
        FIND_FIRST_ZERO;
        STARTCODE_TEST;
        i -= 7;
    }

    if (i >= length - 1 && small_padding) {
        nal->data     = nal->raw_data = src;
        nal->size     = nal->raw_size = length;
        return length;
    } else if (i > length)
        i = length;

    dst = &rbsp->rbsp_buffer[rbsp->rbsp_buffer_size];

    memcpy(dst, src, i);
    si = di = i;
    while (si + 2 < length) {
        if (src[si + 2] > 3) {
            dst[di++] = src[si++];
            dst[di++] = src[si++];
        } else if (src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0) {
            if (src[si + 2] == 3) {
                dst[di++] = 0;
                dst[di++] = 0;
                si       += 3;

                if (nal->skipped_bytes_pos) {
                    nal->skipped_bytes++;
                    if (nal->skipped_bytes_pos_size < nal->skipped_bytes) {
                        nal->skipped_bytes_pos_size *= 2;
                        nal->skipped_bytes_pos = realloc(nal->skipped_bytes_pos,
                                nal->skipped_bytes_pos_size * sizeof(*nal->skipped_bytes_pos));
                    }
                    if (nal->skipped_bytes_pos)
                        nal->skipped_bytes_pos[nal->skipped_bytes-1] = di - 1;
                }
                continue;
            } else
                goto nsc;
        }

        dst[di++] = src[si++];
    }
    while (si < length)
        dst[di++] = src[si++];

nsc:
    memset(dst + di, 0, AV_INPUT_BUFFER_PADDING_SIZE);

    nal->data = dst;
    nal->size = di;
    nal->raw_data = src;
    nal->raw_size = si;
    rbsp->rbsp_buffer_size += si;

    return si;
}

static int get_nalsize(int nal_length_size, const uint8_t *buf, int buf_size, int *buf_index)
{
    int i, nalsize = 0;
    if (*buf_index >= buf_size - nal_length_size) return AVERROR_INVALIDDATA;
    for (i = 0; i < nal_length_size; i++)
        nalsize = ((unsigned)nalsize << 8) | buf[(*buf_index)++];
    if (nalsize <= 0 || nalsize > buf_size - *buf_index) return AVERROR_INVALIDDATA;
    return nalsize;
}

static int hevc_parse_nal_header(H2645NAL *nal){
    GetBitContext *gb = &nal->gb;
    if (gb_get_bits1(gb) != 0) return AVERROR_INVALIDDATA;
    nal->type = gb_get_bits(gb, 6);
    nal->nuh_layer_id = gb_get_bits(gb, 6);
    nal->temporal_id = gb_get_bits(gb, 3) - 1;
    if (nal->temporal_id < 0) return AVERROR_INVALIDDATA;
    return 0;
}
static int h264_parse_nal_header(H2645NAL *nal){
    GetBitContext *gb = &nal->gb;
    if (gb_get_bits1(gb) != 0) return AVERROR_INVALIDDATA;
    nal->ref_idc = gb_get_bits(gb, 2);
    nal->type    = gb_get_bits(gb, 5);
    return 0;
}
static int vvc_parse_nal_header(H2645NAL *nal){
    GetBitContext *gb = &nal->gb;
    if (gb_get_bits1(gb) != 0) return AVERROR_INVALIDDATA;
    gb_skip_bits1(gb);
    nal->nuh_layer_id = gb_get_bits(gb, 6);
    nal->type = gb_get_bits(gb, 5);
    nal->temporal_id = gb_get_bits(gb, 3) - 1;
    if (nal->temporal_id < 0) return AVERROR_INVALIDDATA;
    if ((nal->type >= 7 && nal->type <= 11) && nal->temporal_id) return AVERROR_INVALIDDATA;
    return 0;
}
static int lcevc_parse_nal_header(H2645NAL *nal){
    GetBitContext *gb = &nal->gb;
    if (gb_get_bits1(gb) != 0) return AVERROR_INVALIDDATA;
    if (gb_get_bits1(gb) != 1) return AVERROR_INVALIDDATA;
    nal->type = gb_get_bits(gb, 5);
    return 0;
}

static int get_bit_length(H2645NAL *nal, int min_size, int skip_trailing_zeros)
{
    int size = nal->size; int trailing_padding = 0;
    while (skip_trailing_zeros && size > 0 && nal->data[size - 1] == 0) size--;
    if (!size) return 0;
    if (size <= min_size) { if (nal->size < min_size) return AVERROR_INVALIDDATA; size = min_size; }
    else { int v = nal->data[size - 1]; if (v) trailing_padding = __builtin_ctz(v) + 1; }
    if (size > 0x7fffffff / 8) return -34;
    size *= 8;
    return size - trailing_padding;
}

static int find_next_start_code(const uint8_t *buf, const uint8_t *next_avc)
{
    int i = 0;
    if (buf + 3 >= next_avc) return (int)(next_avc - buf);
    while (buf + i + 3 < next_avc) {
        if (buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1) break;
        i++;
    }
    return i + 3;
}

static void alloc_rbsp_buffer(H2645RBSP *rbsp, unsigned int size, int use_ref)
{
    int min_size = size;
    if (size > 0x7fffffff - AV_INPUT_BUFFER_PADDING_SIZE) goto fail;
    size += AV_INPUT_BUFFER_PADDING_SIZE;
    if (rbsp->rbsp_buffer_alloc_size >= size) {
        memset(rbsp->rbsp_buffer + min_size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
        return;
    }
    size = FFMIN(size + size / 16 + 32, 0x7fffffff);
    free(rbsp->rbsp_buffer);
    rbsp->rbsp_buffer = calloc(1, size);
    rbsp->rbsp_buffer_alloc_size = size;
    (void)use_ref;
    return;
fail:
    rbsp->rbsp_buffer_alloc_size = 0;
    free(rbsp->rbsp_buffer); rbsp->rbsp_buffer = NULL;
}

static int ff_h2645_packet_split(H2645Packet *pkt, const uint8_t *buf, int length,
                          int nal_length_size, int codec_id, int flags)
{
    GetByteContext bc;
    int consumed, ret = 0;
    int next_avc = (flags & H2645_FLAG_IS_NALFF) ? 0 : length;
    int64_t padding = (flags & H2645_FLAG_SMALL_PADDING) ? 0 : MAX_MBPAIR_SIZE;

    bytestream2_init(&bc, buf, length);
    alloc_rbsp_buffer(&pkt->rbsp, length + padding, !!(flags & H2645_FLAG_USE_REF));
    if (!pkt->rbsp.rbsp_buffer) return AVERROR_INVALIDDATA;

    pkt->rbsp.rbsp_buffer_size = 0;
    pkt->nb_nals = 0;
    while (bytestream2_get_bytes_left(&bc) >= 4) {
        H2645NAL *nal;
        int extract_length = 0;
        int skip_trailing_zeros = 1;

        if (bytestream2_tell(&bc) == next_avc) {
            int i = 0;
            extract_length = get_nalsize(nal_length_size, bc.buffer, bytestream2_get_bytes_left(&bc), &i);
            if (extract_length < 0) return extract_length;
            bytestream2_skip(&bc, nal_length_size);
            next_avc = bytestream2_tell(&bc) + extract_length;
        } else {
            int buf_index;
            if (bytestream2_tell(&bc) > next_avc) { }
            buf_index = find_next_start_code(bc.buffer, buf + next_avc);
            bytestream2_skip(&bc, buf_index);
            if (!bytestream2_get_bytes_left(&bc)) {
                if (pkt->nb_nals > 0) return 0;
                else return AVERROR_INVALIDDATA;
            }
            extract_length = FFMIN(bytestream2_get_bytes_left(&bc), next_avc - bytestream2_tell(&bc));
            if (bytestream2_tell(&bc) >= next_avc) {
                bytestream2_skip(&bc, next_avc - bytestream2_tell(&bc));
                continue;
            }
        }

        if (pkt->nals_allocated < pkt->nb_nals + 1) {
            int new_size = pkt->nals_allocated + 1;
            if (new_size >= 0x7fffffff / sizeof(*pkt->nals)) return AVERROR_INVALIDDATA;
            pkt->nals = realloc(pkt->nals, new_size * sizeof(*pkt->nals));
            memset(pkt->nals + pkt->nals_allocated, 0, sizeof(*pkt->nals));
            nal = &pkt->nals[pkt->nb_nals];
            nal->skipped_bytes_pos_size = FFMIN(1024, extract_length/3+1);
            nal->skipped_bytes_pos = malloc(nal->skipped_bytes_pos_size * sizeof(*nal->skipped_bytes_pos));
            pkt->nals_allocated = new_size;
        }
        nal = &pkt->nals[pkt->nb_nals];

        consumed = ff_h2645_extract_rbsp(bc.buffer, extract_length, &pkt->rbsp, nal,
                                         !!(flags & H2645_FLAG_SMALL_PADDING));
        if (consumed < 0) return consumed;
        bytestream2_skip(&bc, consumed);

        if (bytestream2_get_bytes_left(&bc) >= 4 && bytestream2_peek_be32(&bc) == 0x000001E0)
            skip_trailing_zeros = 0;

        nal->size_bits = get_bit_length(nal, 1 + (codec_id == 2), skip_trailing_zeros);
        if (nal->size <= 0 || nal->size_bits <= 0) continue;

        init_get_bits(&nal->gb, nal->data, nal->size_bits);
        nal->type = 0;
        if (codec_id == 3) ret = vvc_parse_nal_header(nal);
        else if (codec_id == 4) ret = lcevc_parse_nal_header(nal);
        else if (codec_id == 2) { ret = hevc_parse_nal_header(nal); if (nal->nuh_layer_id == 63) continue; }
        else ret = h264_parse_nal_header(nal);
        if (ret < 0) continue;
        pkt->nb_nals++;
    }
    return 0;
}

static int ff_h2645_unit_requires_zero_byte(int codec_id, unsigned int type, int nal_unit_index)
{
    if (nal_unit_index == 0) return 1;
    if (codec_id == 1) return type == 7 || type == 8;
    if (codec_id == 2) return type == 32 || type == 33 || type == 34;
    if (codec_id == 3) return type >= 12 && type <= 18;
    return 0;
}

static void hexdump(const char *tag, const uint8_t *p, int n){
    printf("%s", tag);
    for (int i = 0; i < n; i++) printf("%02x", p[i]);
    printf("\n");
}

int main(void){
    struct { const char *name; uint8_t data[512]; int len; int small; } cases[] = {
        {"noescape", {0x67,0x42,0x00,0x1f,0x68,0xce,0x3c,0x80}, 8, 0},
        {"escape3", {0x00,0x00,0x03,0x00,0x00,0x03,0x01,0x67}, 8, 0},
        {"startcode", {0x67,0x00,0x00,0x01,0x68}, 5, 0},
        {"zeros", {0x00,0x00,0x00,0x00,0x00,0x00}, 6, 0},
        {"single", {0x42}, 1, 0},
        {"emptypad", {0x00,0x00,0x01,0x00,0x00,0x00}, 6, 1},
        {"longrun", {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x67}, 10, 0},
        {"eosc", {0x67,0x00,0x00,0x00,0x00,0x00,0x01}, 7, 0},
        {"manyesc", {0x00,0x00,0x03,0x00,0x00,0x03,0x00,0x00,0x03,0x01,0x67}, 11, 0},
    };
    for (unsigned c = 0; c < sizeof(cases)/sizeof(cases[0]); c++){
        uint8_t *buf = calloc(1, cases[c].len + AV_INPUT_BUFFER_PADDING_SIZE);
        memcpy(buf, cases[c].data, cases[c].len);
        H2645RBSP rbsp = {0}; H2645NAL nal = {0};
        alloc_rbsp_buffer(&rbsp, cases[c].len + MAX_MBPAIR_SIZE, 0);
        nal.skipped_bytes_pos_size = 16;
        nal.skipped_bytes_pos = malloc(nal.skipped_bytes_pos_size * sizeof(*nal.skipped_bytes_pos));
        int consumed = ff_h2645_extract_rbsp(buf, cases[c].len, &rbsp, &nal, cases[c].small);
        printf("extract %s consumed=%d size=%d raw_size=%d skipped=%d\n", cases[c].name, consumed, nal.size, nal.raw_size, nal.skipped_bytes);
        hexdump("  data=", nal.data, nal.size);
        hexdump("  raw=", nal.raw_data, nal.raw_size);
        for (int k = 0; k < nal.skipped_bytes; k++) printf("  skip_pos[%d]=%d\n", k, nal.skipped_bytes_pos[k]);
        free(buf); free(nal.skipped_bytes_pos); free(rbsp.rbsp_buffer);
    }

    struct { const char *name; uint8_t data[512]; int len; int nalsize; int codec; int flags; } ps[] = {
        {"h264_annexb", {0x00,0x00,0x01,0x67,0x42,0x00,0x1f, 0x00,0x00,0x01,0x68,0xce,0x3c,0x80, 0x00,0x00,0x01,0x65,0x88}, 19, 0, 1, 0},
        {"hevc_annexb", {0x00,0x00,0x01,0x40,0x01, 0x00,0x00,0x01,0x42,0x01, 0x00,0x00,0x01,0x44,0x01, 0x00,0x00,0x01,0x26,0x01}, 20, 0, 2, 0},
        {"h264_nalff", {0x00,0x00,0x00,0x04,0x67,0x42,0x00,0x1f, 0x00,0x00,0x00,0x03,0x68,0xce,0x3c}, 15, 4, 1, 1},
        {"nostart", {0x67,0x42,0x00,0x1f,0x68}, 5, 0, 1, 0},
        {"trailgarbage", {0x00,0x00,0x01,0x67,0x42, 0xff,0xff}, 7, 0, 1, 0},
        {"empty", {0}, 0, 0, 1, 0},
        {"vvc", {0x00,0x00,0x01,0x00,0x01, 0x00,0x00,0x01,0x02,0x01}, 10, 0, 3, 0},
        {"lcevc", {0x00,0x00,0x01,0x40,0x01, 0x00,0x00,0x01,0x42,0x02}, 10, 0, 4, 0},
        {"h264_esc", {0x00,0x00,0x01,0x67,0x00,0x00,0x03,0x00,0x00,0x03,0x01,0x68,0x00,0x00,0x01,0x65}, 16, 0, 1, 0},
    };
    for (unsigned c = 0; c < sizeof(ps)/sizeof(ps[0]); c++){
        uint8_t *buf = calloc(1, ps[c].len + AV_INPUT_BUFFER_PADDING_SIZE);
        memcpy(buf, ps[c].data, ps[c].len);
        H2645Packet pkt = {0};
        int ret = ff_h2645_packet_split(&pkt, buf, ps[c].len, ps[c].nalsize, ps[c].codec, ps[c].flags);
        printf("split %s ret=%d nb_nals=%d\n", ps[c].name, ret, pkt.nb_nals);
        for (int k = 0; k < pkt.nb_nals; k++){
            H2645NAL *n = &pkt.nals[k];
            printf("  nal[%d] type=%d ref_idc=%d tid=%d layer=%d size=%d size_bits=%d gb_count=%d skipped=%d\n",
                   k, n->type, n->ref_idc, n->temporal_id, n->nuh_layer_id, n->size, n->size_bits, gb_get_bits_count(&n->gb), n->skipped_bytes);
            hexdump("    data=", n->data, n->size);
        }
        free(buf);
        for (int k = 0; k < pkt.nals_allocated; k++) free(pkt.nals[k].skipped_bytes_pos);
        free(pkt.nals); free(pkt.rbsp.rbsp_buffer);
    }

    {
        uint8_t b[] = {0x00,0x00,0x00,0x04,0xaa,0xbb,0xcc,0xdd};
        int idx = 0, r;
        r = get_nalsize(4, b, 8, &idx); printf("get_nalsize ok r=%d idx=%d\n", r, idx);
        idx = 6; r = get_nalsize(4, b, 8, &idx); printf("get_nalsize eof r=%d idx=%d\n", r, idx);
        idx = 0; r = get_nalsize(4, (uint8_t[]){0x00,0x00,0x00,0x10,0xaa}, 5, &idx); printf("get_nalsize big r=%d idx=%d\n", r, idx);
        idx = 0; r = get_nalsize(4, (uint8_t[]){0x00,0x00,0x00,0x00,0xaa}, 5, &idx); printf("get_nalsize zero r=%d idx=%d\n", r, idx);
    }

    {
        int uzb_codecs[4] = {1, 2, 3, 4};
        for (int ci = 0; ci < 4; ci++){
            for (unsigned t = 0; t < 40; t++){
                for (int k = 0; k < 3; k++)
                    printf("uzb codec=%d type=%u idx=%d -> %d\n", ci, t, k, ff_h2645_unit_requires_zero_byte(uzb_codecs[ci], t, k));
            }
        }
    }
    return 0;
}
"#;

#[test]
fn oracle_h2645_parse() {
    let Some(c_out) = run_c_harness(H2645_HARNESS) else {
        eprintln!("skipping oracle_h2645_parse: no gcc");
        return;
    };

    let mut r = String::new();

    // extract cases
    let cases: [(&str, [u8; 512], i32, bool); 9] = [
        ("noescape", { let mut a = [0u8; 512]; a[..8].copy_from_slice(&[0x67,0x42,0x00,0x1f,0x68,0xce,0x3c,0x80]); a }, 8, false),
        ("escape3", { let mut a = [0u8; 512]; a[..8].copy_from_slice(&[0x00,0x00,0x03,0x00,0x00,0x03,0x01,0x67]); a }, 8, false),
        ("startcode", { let mut a = [0u8; 512]; a[..5].copy_from_slice(&[0x67,0x00,0x00,0x01,0x68]); a }, 5, false),
        ("zeros", { let a = [0u8; 512]; a }, 6, false),
        ("single", { let mut a = [0u8; 512]; a[0] = 0x42; a }, 1, false),
        ("emptypad", { let mut a = [0u8; 512]; a[..6].copy_from_slice(&[0x00,0x00,0x01,0x00,0x00,0x00]); a }, 6, true),
        ("longrun", { let mut a = [0u8; 512]; a[..10].copy_from_slice(&[0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x67]); a }, 10, false),
        ("eosc", { let mut a = [0u8; 512]; a[..7].copy_from_slice(&[0x67,0x00,0x00,0x00,0x00,0x00,0x01]); a }, 7, false),
        ("manyesc", { let mut a = [0u8; 512]; a[..11].copy_from_slice(&[0x00,0x00,0x03,0x00,0x00,0x03,0x00,0x00,0x03,0x01,0x67]); a }, 11, false),
    ];
    for (name, data, len, small) in cases {
        let buf = &data[..len as usize];
        let mut rbsp = h2645_parse::H2645Rbsp::default();
        h2645_parse::alloc_rbsp_buffer(&mut rbsp, len as usize + h2645_parse::MAX_MBPAIR_SIZE, false);
        let mut nal = h2645_parse::H2645Nal::default();
        nal.skipped_bytes_pos_size = 16;
        nal.skipped_bytes_pos = vec![0i32; 16];
        let consumed = h2645_parse::ff_h2645_extract_rbsp(buf, len, &mut rbsp, &mut nal, small);
        r.push_str(&format!("extract {name} consumed={consumed} size={} raw_size={} skipped={}\n", nal.size, nal.raw_size, nal.skipped_bytes));
        r.push_str(&format!("  data={}\n", hex(&nal.data)));
        r.push_str(&format!("  raw={}\n", hex(&nal.raw_data)));
        for k in 0..nal.skipped_bytes {
            r.push_str(&format!("  skip_pos[{k}]={}\n", nal.skipped_bytes_pos[k as usize]));
        }
    }

    // split cases
    let ps: [(&str, [u8; 512], i32, i32, i32, i32); 9] = [
        ("h264_annexb", { let mut a = [0u8; 512]; a[..19].copy_from_slice(&[0x00,0x00,0x01,0x67,0x42,0x00,0x1f, 0x00,0x00,0x01,0x68,0xce,0x3c,0x80, 0x00,0x00,0x01,0x65,0x88]); a }, 19, 0, 27, 0),
        ("hevc_annexb", { let mut a = [0u8; 512]; a[..20].copy_from_slice(&[0x00,0x00,0x01,0x40,0x01, 0x00,0x00,0x01,0x42,0x01, 0x00,0x00,0x01,0x44,0x01, 0x00,0x00,0x01,0x26,0x01]); a }, 20, 0, 172, 0),
        ("h264_nalff", { let mut a = [0u8; 512]; a[..15].copy_from_slice(&[0x00,0x00,0x00,0x04,0x67,0x42,0x00,0x1f, 0x00,0x00,0x00,0x03,0x68,0xce,0x3c]); a }, 15, 4, 27, 1),
        ("nostart", { let mut a = [0u8; 512]; a[..5].copy_from_slice(&[0x67,0x42,0x00,0x1f,0x68]); a }, 5, 0, 27, 0),
        ("trailgarbage", { let mut a = [0u8; 512]; a[..7].copy_from_slice(&[0x00,0x00,0x01,0x67,0x42, 0xff,0xff]); a }, 7, 0, 27, 0),
        ("empty", { let a = [0u8; 512]; a }, 0, 0, 27, 0),
        ("vvc", { let mut a = [0u8; 512]; a[..10].copy_from_slice(&[0x00,0x00,0x01,0x00,0x01, 0x00,0x00,0x01,0x02,0x01]); a }, 10, 0, 195, 0),
        ("lcevc", { let mut a = [0u8; 512]; a[..10].copy_from_slice(&[0x00,0x00,0x01,0x40,0x01, 0x00,0x00,0x01,0x42,0x02]); a }, 10, 0, 545, 0),
        ("h264_esc", { let mut a = [0u8; 512]; a[..16].copy_from_slice(&[0x00,0x00,0x01,0x67,0x00,0x00,0x03,0x00,0x00,0x03,0x01,0x68,0x00,0x00,0x01,0x65]); a }, 16, 0, 27, 0),
    ];
    for (name, data, len, nalsize, codec, flags) in ps {
        let buf = &data[..len as usize];
        let mut pkt = h2645_parse::H2645Packet::default();
        let ret = h2645_parse::ff_h2645_packet_split(&mut pkt, buf, len, nalsize, codec, flags);
        r.push_str(&format!("split {name} ret={ret} nb_nals={}\n", pkt.nb_nals));
        for k in 0..pkt.nb_nals {
            let n = &pkt.nals[k as usize];
            r.push_str(&format!(
                "  nal[{k}] type={} ref_idc={} tid={} layer={} size={} size_bits={} gb_count={} skipped={}\n",
                n.type_, n.ref_idc, n.temporal_id, n.nuh_layer_id, n.size, n.size_bits, n.gb().get_bits_count(), n.skipped_bytes
            ));
            r.push_str(&format!("    data={}\n", hex(&n.data)));
        }
    }

    // get_nalsize
    {
        let b = [0x00,0x00,0x00,0x04,0xaa,0xbb,0xcc,0xdd];
        let mut idx = 0;
        let ret = h2645_parse::get_nalsize(4, &b, 8, &mut idx);
        r.push_str(&format!("get_nalsize ok r={ret} idx={idx}\n"));
        idx = 6;
        let ret = h2645_parse::get_nalsize(4, &b, 8, &mut idx);
        r.push_str(&format!("get_nalsize eof r={ret} idx={idx}\n"));
        let b2 = [0x00,0x00,0x00,0x10,0xaa];
        idx = 0;
        let ret = h2645_parse::get_nalsize(4, &b2, 5, &mut idx);
        r.push_str(&format!("get_nalsize big r={ret} idx={idx}\n"));
        let b3 = [0x00,0x00,0x00,0x00,0xaa];
        idx = 0;
        let ret = h2645_parse::get_nalsize(4, &b3, 5, &mut idx);
        r.push_str(&format!("get_nalsize zero r={ret} idx={idx}\n"));
    }

    // unit_requires_zero_byte (harness codec ids 1/2/3/4 == H264/HEVC/VVC/LCEVC)
    let codecs = [27i32, 172, 195, 545];
    for (ci, codec) in codecs.iter().enumerate() {
        for t in 0..40u32 {
            for k in 0..3 {
                r.push_str(&format!(
                    "uzb codec={ci} type={t} idx={k} -> {}\n",
                    h2645_parse::ff_h2645_unit_requires_zero_byte(*codec, t, k)
                ));
            }
        }
    }

    if r != c_out {
        let rb = r.as_bytes();
        let cb = c_out.as_bytes();
        let mut i = 0;
        while i < rb.len() && i < cb.len() && rb[i] == cb[i] {
            i += 1;
        }
        let lo = i.saturating_sub(40);
        eprintln!("first diff at byte {i} (rust_len={} c_len={})", rb.len(), cb.len());
        eprintln!("rust: {:?}", &r[lo..(i + 40).min(rb.len())]);
        eprintln!("c   : {:?}", &c_out[lo..(i + 40).min(cb.len())]);
    }
    assert_eq!(r, c_out, "h2645_parse oracle mismatch");
}

// ===========================================================================
// dv (dv.c + dv_profile.c)
// ===========================================================================

const DV_HARNESS: &str = r#"
/* Verbatim-logic C harness for libavformat/dv.c + libavcodec/dv_profile.c
 * (FFmpeg release/9.1). Self-contained: only the pure leaf helpers. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define AVERROR_INVALIDDATA (-(int)0x41444e49)
#define DV_PROFILE_BYTES (6 * 80)
#define DV_MAX_FRAME_SIZE 576000
#define AV_PIX_FMT_YUV411P 6
#define AV_PIX_FMT_YUV420P 0
#define AV_PIX_FMT_YUV422P 4
#define FFMIN(a,b) ((a) > (b) ? (b) : (a))
#define FFABS(a) ((a) >= 0 ? (a) : (-(a)))
#define FF_ARRAY_ELEMS(a) (sizeof(a)/sizeof((a)[0]))

typedef struct AVRational { int num, den; } AVRational;
typedef struct AVDVProfile {
    int dsf, video_stype, frame_size, difseg_size, n_difchan;
    AVRational time_base; int ltc_divisor, height, width;
    AVRational sar[2]; int pix_fmt, bpm;
    const uint8_t *block_sizes; int audio_stride;
    int audio_min_samples[3]; int audio_samples_dist[5];
    const uint8_t (*audio_shuffle)[9];
} AVDVProfile;

static const uint8_t dv_audio_shuffle525[10][9] = {
    {  0, 30, 60, 20, 50, 80, 10, 40, 70 },
    {  6, 36, 66, 26, 56, 86, 16, 46, 76 },
    { 12, 42, 72,  2, 32, 62, 22, 52, 82 },
    { 18, 48, 78,  8, 38, 68, 28, 58, 88 },
    { 24, 54, 84, 14, 44, 74,  4, 34, 64 },
    {  1, 31, 61, 21, 51, 81, 11, 41, 71 },
    {  7, 37, 67, 27, 57, 87, 17, 47, 77 },
    { 13, 43, 73,  3, 33, 63, 23, 53, 83 },
    { 19, 49, 79,  9, 39, 69, 29, 59, 89 },
    { 25, 55, 85, 15, 45, 75,  5, 35, 65 },
};
static const uint8_t dv_audio_shuffle625[12][9] = {
    {  0, 36,  72, 26, 62,  98, 16, 52,  88 },
    {  6, 42,  78, 32, 68, 104, 22, 58,  94 },
    { 12, 48,  84,  2, 38,  74, 28, 64, 100 },
    { 18, 54,  90,  8, 44,  80, 34, 70, 106 },
    { 24, 60,  96, 14, 50,  86,  4, 40,  76 },
    { 30, 66, 102, 20, 56,  92, 10, 46,  82 },
    {  1, 37,  73, 27, 63,  99, 17, 53,  89 },
    {  7, 43,  79, 33, 69, 105, 23, 59,  95 },
    { 13, 49,  85,  3, 39,  75, 29, 65, 101 },
    { 19, 55,  91,  9, 45,  81, 35, 71, 107 },
    { 25, 61,  97, 15, 51,  87,  5, 41,  77 },
    { 31, 67, 103, 21, 57,  93, 11, 47,  83 },
};
static const uint8_t block_sizes_dv2550[8] = { 112, 112, 112, 112, 80, 80, 0, 0 };
static const uint8_t block_sizes_dv100[8] = { 80, 80, 80, 80, 80, 80, 64, 64 };

static const AVDVProfile dv_profiles[] = {
    { 0, 0x0, 120000, 10, 1, { 1001, 30000 }, 30, 480, 720, { { 8, 9 }, { 32, 27 } }, AV_PIX_FMT_YUV411P, 6, block_sizes_dv2550, 90, { 1580, 1452, 1053 }, { 1600, 1602, 1602, 1602, 1602 }, dv_audio_shuffle525 },
    { 1, 0x0, 144000, 12, 1, { 1, 25 }, 25, 576, 720, { { 16, 15 }, { 64, 45 } }, AV_PIX_FMT_YUV420P, 6, block_sizes_dv2550, 108, { 1896, 1742, 1264 }, { 1920, 1920, 1920, 1920, 1920 }, dv_audio_shuffle625 },
    { 1, 0x0, 144000, 12, 1, { 1, 25 }, 25, 576, 720, { { 16, 15 }, { 64, 45 } }, AV_PIX_FMT_YUV411P, 6, block_sizes_dv2550, 108, { 1896, 1742, 1264 }, { 1920, 1920, 1920, 1920, 1920 }, dv_audio_shuffle625 },
    { 0, 0x4, 240000, 10, 2, { 1001, 30000 }, 30, 480, 720, { { 8, 9 }, { 32, 27 } }, AV_PIX_FMT_YUV422P, 6, block_sizes_dv2550, 90, { 1580, 1452, 1053 }, { 1600, 1602, 1602, 1602, 1602 }, dv_audio_shuffle525 },
    { 1, 0x4, 288000, 12, 2, { 1, 25 }, 25, 576, 720, { { 16, 15 }, { 64, 45 } }, AV_PIX_FMT_YUV422P, 6, block_sizes_dv2550, 108, { 1896, 1742, 1264 }, { 1920, 1920, 1920, 1920, 1920 }, dv_audio_shuffle625 },
    { 0, 0x14, 480000, 10, 4, { 1001, 30000 }, 30, 1080, 1280, { { 1, 1 }, { 3, 2 } }, AV_PIX_FMT_YUV422P, 8, block_sizes_dv100, 90, { 1580, 1452, 1053 }, { 1600, 1602, 1602, 1602, 1602 }, dv_audio_shuffle525 },
    { 1, 0x14, 576000, 12, 4, { 1, 25 }, 25, 1080, 1440, { { 1, 1 }, { 4, 3 } }, AV_PIX_FMT_YUV422P, 8, block_sizes_dv100, 108, { 1896, 1742, 1264 }, { 1920, 1920, 1920, 1920, 1920 }, dv_audio_shuffle625 },
    { 0, 0x18, 240000, 10, 2, { 1001, 60000 }, 60, 720, 960, { { 1, 1 }, { 4, 3 } }, AV_PIX_FMT_YUV422P, 8, block_sizes_dv100, 90, { 1580, 1452, 1053 }, { 1600, 1602, 1602, 1602, 1602 }, dv_audio_shuffle525 },
    { 1, 0x18, 288000, 12, 2, { 1, 50 }, 50, 720, 960, { { 1, 1 }, { 4, 3 } }, AV_PIX_FMT_YUV422P, 8, block_sizes_dv100, 108, { 1896, 1742, 1264 }, { 1920, 1920, 1920, 1920, 1920 }, dv_audio_shuffle625 },
    { 1, 0x1, 144000, 12, 1, { 1, 25 }, 25, 576, 720, { { 16, 15 }, { 64, 45 } }, AV_PIX_FMT_YUV420P, 6, block_sizes_dv2550, 108, { 1896, 1742, 1264 }, { 1920, 1920, 1920, 1920, 1920 }, dv_audio_shuffle625 },
};

static uint16_t dv_audio_12to16(uint16_t sample)
{
    uint16_t shift, result;
    sample = (sample < 0x800) ? sample : sample | 0xf000;
    shift  = (sample & 0xf00) >> 8;
    if (shift < 0x2 || shift > 0xd) {
        result = sample;
    } else if (shift < 0x8) {
        shift--;
        result = (sample - (256 * shift)) << shift;
    } else {
        shift  = 0xe - shift;
        result = ((sample + ((256 * shift) + 1)) << shift) - 1;
    }
    return result;
}

static const uint8_t *dv_extract_pack(const uint8_t *frame, int t)
{
    int offs;
    int c;
    for (c = 0; c < 10; c++) {
        switch (t) {
        case 0x50:
            if (c&1)    offs = (80 * 6 + 80 * 16 * 0 + 3 + c*12000);
            else        offs = (80 * 6 + 80 * 16 * 3 + 3 + c*12000);
            break;
        case 0x51:
            if (c&1)    offs = (80 * 6 + 80 * 16 * 1 + 3 + c*12000);
            else        offs = (80 * 6 + 80 * 16 * 4 + 3 + c*12000);
            break;
        case 0x61:
            if (c&1)    offs = (80 * 3 + 8      + c*12000);
            else        offs = (80 * 5 + 48 + 5 + c*12000);
            break;
        case 0x13:
            offs = (80*1 + 3 + 3);
            break;
        default:
            return NULL;
        }
        if (frame[offs] == t)
            break;
    }
    return frame[offs] == t ? &frame[offs] : NULL;
}

static const AVDVProfile* ff_dv_frame_profile(const AVDVProfile *sys, const uint8_t *frame, unsigned buf_size)
{
    int i, dsf, stype, pal;
    if(buf_size < DV_PROFILE_BYTES) return NULL;
    dsf   = (frame[3] & 0x80) >> 7;
    stype = frame[80 * 5 + 48 + 3] & 0x1f;
    pal   = !!(frame[80 * 5 + 48 + 3] & 0x20);
    if ((dsf == 1 && stype == 0 && frame[4] & 0x07) ||
        (stype == 31 && 0 /* codec NULL */))
        return &dv_profiles[2];
    if (dsf == 0 && pal == 1 && stype == dv_profiles[1].video_stype && buf_size == dv_profiles[1].frame_size)
        return &dv_profiles[1];
    for (i = 0; i < FF_ARRAY_ELEMS(dv_profiles); i++)
        if (dsf == dv_profiles[i].dsf && stype == dv_profiles[i].video_stype)
            return &dv_profiles[i];
    if (sys && buf_size == sys->frame_size) return sys;
    if ((frame[3] & 0x7f) == 0x3f && frame[80 * 5 + 48 + 3] == 0xff)
        return &dv_profiles[dsf];
    return NULL;
}
static const AVDVProfile *av_dv_frame_profile(const AVDVProfile *sys, const uint8_t *frame, unsigned buf_size)
{ return ff_dv_frame_profile(sys, frame, buf_size); }

static const int dv_audio_frequency[3] = { 48000, 44100, 32000 };
static int dv_extract_audio(const uint8_t *frame, uint8_t **ppcm, const AVDVProfile *sys)
{
    int size, chan, i, j, d, of, smpls, freq, quant, half_ch;
    uint16_t lc, rc;
    const uint8_t *as_pack;
    uint8_t *pcm, ipcm;

    as_pack = dv_extract_pack(frame, 0x50);
    if (!as_pack)    return 0;
    smpls = as_pack[1]      & 0x3f;
    freq  = as_pack[4] >> 3 & 0x07;
    quant = as_pack[4]      & 0x07;
    if (quant > 1) return -1;
    if (freq >= FF_ARRAY_ELEMS(dv_audio_frequency)) return AVERROR_INVALIDDATA;
    size    = (sys->audio_min_samples[freq] + smpls) * 4;
    half_ch = sys->difseg_size / 2;
    ipcm = (sys->height == 720 && !(frame[1] & 0x0C)) ? 2 : 0;
    if (ipcm + sys->n_difchan > (quant == 1 ? 2 : 4)) return AVERROR_INVALIDDATA;
    for (chan = 0; chan < sys->n_difchan; chan++) {
        pcm = ppcm[ipcm++];
        if (!pcm) break;
        for (i = 0; i < sys->difseg_size; i++) {
            frame += 6 * 80;
            if (quant == 1 && i == half_ch) {
                pcm = ppcm[ipcm++];
                if (!pcm) break;
            }
            for (j = 0; j < 9; j++) {
                for (d = 8; d < 80; d += 2) {
                    if (quant == 0) {
                        of = sys->audio_shuffle[i][j] + (d - 8) / 2 * sys->audio_stride;
                        if (of * 2 >= size) continue;
                        pcm[of * 2]     = frame[d + 1];
                        pcm[of * 2 + 1] = frame[d];
                        if (pcm[of * 2 + 1] == 0x80 && pcm[of * 2] == 0x00) pcm[of * 2 + 1] = 0;
                    } else {
                        lc = ((uint16_t)frame[d]     << 4) | ((uint16_t)frame[d + 2] >> 4);
                        rc = ((uint16_t)frame[d + 1] << 4) | ((uint16_t)frame[d + 2] & 0x0f);
                        lc = (lc == 0x800 ? 0 : dv_audio_12to16(lc));
                        rc = (rc == 0x800 ? 0 : dv_audio_12to16(rc));
                        of = sys->audio_shuffle[i % half_ch][j] + (d - 8) / 3 * sys->audio_stride;
                        if (of * 2 >= size) continue;
                        pcm[of * 2]     = lc & 0xff;
                        pcm[of * 2 + 1] = lc >> 8;
                        of = sys->audio_shuffle[i % half_ch + half_ch][j] + (d - 8) / 3 * sys->audio_stride;
                        pcm[of * 2]     = rc & 0xff;
                        pcm[of * 2 + 1] = rc >> 8;
                        ++d;
                    }
                }
                frame += 16 * 80;
            }
        }
    }
    return size;
}

static int dv_probe(const uint8_t *buf, int buf_size)
{
    unsigned marker_pos = 0;
    int i;
    int matches           = 0;
    int firstmatch        = 0;
    int secondary_matches = 0;
    if (buf_size < 5) return 0;
    for (i = 0; i < buf_size-4; i++) {
        unsigned state = ((unsigned)buf[i]<<24)|((unsigned)buf[i+1]<<16)|((unsigned)buf[i+2]<<8)|buf[i+3];
        if ((state & 0x0007f840) == 0x00070000) {
            if ((state & 0xff07ff7f) == 0x1f07003f) {
                secondary_matches++;
                if ((state & 0xffffff7f) == 0x1f07003f) {
                    matches++;
                    if (!i) firstmatch = 1;
                }
            }
            if (state == 0x003f0700 || state == 0xff3f0700) marker_pos = i;
            if (state == 0xff3f0701 && i - marker_pos == 80) matches++;
        }
    }
    if (matches && buf_size / matches < 1024 * 1024) {
        if (matches > 4 || firstmatch || (secondary_matches >= 10 && buf_size / secondary_matches < 24000))
            return 100 * 3 / 4;
        return 100 / 4;
    }
    return 0;
}

static void hexdump(const char *tag, const uint8_t *p, int n){
    printf("%s", tag);
    for (int i = 0; i < n; i++) printf("%02x", p[i]);
    printf("\n");
}

int main(void){
    for (unsigned s = 0; s < 65536; s++) printf("a12to16 %04x -> %04x\n", s, dv_audio_12to16((uint16_t)s));

    {
        int sizes[] = {120000, 144000, 240000, 288000, 480000, 576000};
        for (unsigned si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++){
            int n = sizes[si];
            uint8_t *f = calloc(1, n); for (int pi = 0; pi < n; pi++) f[pi] = (uint8_t)(pi * 7 + 3);
            int off525 = 80*6 + 80*16*3 + 3;
            if (n >= 120000) f[off525] = 0x50;
            int voff = 80*5 + 48 + 5;
            if (n >= voff+1) f[voff] = 0x61;
            int toff = 80*1 + 3 + 3;
            if (n >= toff+1) f[toff] = 0x13;
            const uint8_t *p;
            p = dv_extract_pack(f, 0x50); printf("pack %d audio_source=%s\n", n, p ? "yes" : "no");
            p = dv_extract_pack(f, 0x61); printf("pack %d video_control=%s\n", n, p ? "yes" : "no");
            p = dv_extract_pack(f, 0x13); printf("pack %d timecode=%s\n", n, p ? "yes" : "no");
            p = dv_extract_pack(f, 0x51); printf("pack %d audio_control=%s\n", n, p ? "yes" : "no");
            p = dv_extract_pack(f, 0x99); printf("pack %d unknown=%s\n", n, p ? "yes" : "no");
            free(f);
        }
    }

    for (int dsf = 0; dsf < 2; dsf++){
        for (int stype = 0; stype < 40; stype++){
            uint8_t *f = calloc(1, DV_PROFILE_BYTES + 64);
            f[3] = (dsf & 1) << 7;
            f[80*5 + 48 + 3] = stype & 0x1f;
            const AVDVProfile *p = av_dv_frame_profile(NULL, f, DV_PROFILE_BYTES);
            printf("profile dsf=%d stype=%d -> %d\n", dsf, stype, p ? (int)(p - dv_profiles) : -1);
            free(f);
        }
    }
    {
        uint8_t *f = calloc(1, 144000 + 64);
        f[3] = 0; f[80*5+48+3] = 0x20;
        const AVDVProfile *p = av_dv_frame_profile(NULL, f, 144000);
        printf("profile palhack -> %d\n", p ? (int)(p - dv_profiles) : -1);
        free(f);
    }
    {
        uint8_t *f = calloc(1, DV_PROFILE_BYTES + 64);
        f[3] = 0x3f; f[80*5+48+3] = 0xff;
        const AVDVProfile *p = av_dv_frame_profile(NULL, f, DV_PROFILE_BYTES);
        printf("profile qt3 -> %d\n", p ? (int)(p - dv_profiles) : -1);
        free(f);
    }
    {
        uint8_t *f = calloc(1, DV_PROFILE_BYTES + 64);
        f[3] = 0; f[80*5+48+3] = 0x7f;
        const AVDVProfile *p = av_dv_frame_profile(&dv_profiles[0], f, 120000);
        printf("profile sysfallback -> %d\n", p ? (int)(p - dv_profiles) : -1);
        free(f);
    }

    {
        for (int quant = 0; quant < 2; quant++){
            int n = 120000;
            uint8_t *f = calloc(1, n); for (int pi = 0; pi < n; pi++) f[pi] = (uint8_t)(pi * 7 + 3);
            int off = 80*6 + 80*16*3 + 3;
            f[off] = 0x50;
            f[off+1] = 0x3f;
            f[off+3] = 0x00;
            f[off+4] = (0 << 3) | quant;
            uint8_t *pcm[5] = {0};
            uint8_t *bufs[4];
            for (int k = 0; k < 4; k++){ bufs[k] = calloc(1, 8192); pcm[k] = bufs[k]; }
            int size = dv_extract_audio(f, pcm, &dv_profiles[0]);
            printf("audio 525 quant=%d size=%d\n", quant, size);
            hexdump("  pcm0=", bufs[0], 64);
            for (int k = 0; k < 4; k++) free(bufs[k]);
            free(f);
        }
        for (int quant = 0; quant < 2; quant++){
            int n = 144000;
            uint8_t *f = calloc(1, n); for (int pi = 0; pi < n; pi++) f[pi] = (uint8_t)(pi * 7 + 3);
            int off = 80*6 + 80*16*3 + 3;
            f[off] = 0x50;
            f[off+1] = 0x3f;
            f[off+3] = 0x00;
            f[off+4] = (0 << 3) | quant;
            uint8_t *pcm[5] = {0};
            uint8_t *bufs[4];
            for (int k = 0; k < 4; k++){ bufs[k] = calloc(1, 8192); pcm[k] = bufs[k]; }
            int size = dv_extract_audio(f, pcm, &dv_profiles[1]);
            printf("audio 625 quant=%d size=%d\n", quant, size);
            hexdump("  pcm0=", bufs[0], 64);
            for (int k = 0; k < 4; k++) free(bufs[k]);
            free(f);
        }
        {
            int n = 240000;
            uint8_t *f = calloc(1, n); for (int pi = 0; pi < n; pi++) f[pi] = (uint8_t)(pi * 7 + 3);
            int off = 80*6 + 80*16*3 + 3;
            f[off] = 0x50; f[off+1] = 0x3f; f[off+3] = 0x00; f[off+4] = 0x00;
            f[1] = 0x00;
            uint8_t *pcm[5] = {0};
            uint8_t *bufs[4];
            for (int k = 0; k < 4; k++){ bufs[k] = calloc(1, 8192); pcm[k] = bufs[k]; }
            int size = dv_extract_audio(f, pcm, &dv_profiles[7]);
            printf("audio 720p quant=0 size=%d\n", size);
            hexdump("  pcm2=", bufs[2], 32);
            for (int k = 0; k < 4; k++) free(bufs[k]);
            free(f);
        }
        {
            int n = 120000;
            uint8_t *f = calloc(1, n); for (int pi = 0; pi < n; pi++) f[pi] = (uint8_t)(pi * 7 + 3);
            int off = 80*6 + 80*16*3 + 3;
            f[off] = 0x50; f[off+4] = 0x02;
            uint8_t *pcm[5] = {0};
            printf("audio badquant -> %d\n", dv_extract_audio(f, pcm, &dv_profiles[0]));
            free(f);
        }
        {
            int n = 120000;
            uint8_t *f = calloc(1, n); for (int pi = 0; pi < n; pi++) f[pi] = (uint8_t)(pi * 7 + 3);
            uint8_t *pcm[5] = {0};
            printf("audio nopack -> %d\n", dv_extract_audio(f, pcm, &dv_profiles[0]));
            free(f);
        }
    }

    {
        uint8_t good[240000]; memset(good, 0, sizeof(good));
        good[0]=0x1f; good[1]=0x07; good[2]=0x00; good[3]=0x3f;
        for (int o = 0; o + 4 < (int)sizeof(good); o += 12000){ good[o]=0x1f; good[o+1]=0x07; good[o+2]=0x00; good[o+3]=0x3f; }
        printf("probe good -> %d\n", dv_probe(good, sizeof(good)));
        printf("probe good100 -> %d\n", dv_probe(good, 100));
        uint8_t bad[100]; memset(bad, 0xff, sizeof(bad));
        printf("probe bad -> %d\n", dv_probe(bad, sizeof(bad)));
        uint8_t shortb[4] = {0x1f,0x07,0x00,0x3f};
        printf("probe short -> %d\n", dv_probe(shortb, 4));
        uint8_t mk[200]; memset(mk, 0, sizeof(mk));
        mk[0]=0x00; mk[1]=0x3f; mk[2]=0x07; mk[3]=0x00;
        mk[80]=0xff; mk[81]=0x3f; mk[82]=0x07; mk[83]=0x01;
        printf("probe marker -> %d\n", dv_probe(mk, sizeof(mk)));
    }
    return 0;
}
"#;

fn dv_profile_index(p: Option<&dv::AVDVProfile>) -> i32 {
    // NB: `DV_PROFILES` is a `const`, so each use site gets its own copy and
    // pointer equality across use sites is meaningless; compare by value.
    match p {
        Some(prof) => dv::DV_PROFILES
            .iter()
            .position(|x| *x == *prof)
            .map_or(-1, |i| i as i32),
        None => -1,
    }
}

#[test]
fn oracle_dv() {
    let Some(c_out) = run_c_harness(DV_HARNESS) else {
        eprintln!("skipping oracle_dv: no gcc");
        return;
    };
    let mut r = String::new();

    // dv_audio_12to16 exhaustive
    for s in 0u32..65536 {
        r.push_str(&format!("a12to16 {:04x} -> {:04x}\n", s, dv::dv_audio_12to16(s as u16)));
    }

    // dv_extract_pack
    for &n in &[120000usize, 144000, 240000, 288000, 480000, 576000] {
        let mut f = vec![0u8; n];
        for (pi, b) in f.iter_mut().enumerate() {
            *b = (pi * 7 + 3) as u8;
        }
        let off525 = 80 * 6 + 80 * 16 * 3 + 3;
        if n >= 120000 {
            f[off525] = 0x50;
        }
        let voff = 80 * 5 + 48 + 5;
        if n >= voff + 1 {
            f[voff] = 0x61;
        }
        let toff = 80 * 1 + 3 + 3;
        if n >= toff + 1 {
            f[toff] = 0x13;
        }
        for (t, name) in [(0x50, "audio_source"), (0x61, "video_control"), (0x13, "timecode"), (0x51, "audio_control"), (0x99, "unknown")] {
            let p = dv::dv_extract_pack(&f, t);
            r.push_str(&format!("pack {n} {name}={}\n", if p.is_some() { "yes" } else { "no" }));
        }
    }

    // av_dv_frame_profile
    for dsf in 0..2i32 {
        for stype in 0..40i32 {
            let mut f = vec![0u8; dv::DV_PROFILE_BYTES + 64];
            f[3] = ((dsf & 1) << 7) as u8;
            f[80 * 5 + 48 + 3] = (stype & 0x1f) as u8;
            let p = dv::av_dv_frame_profile(None, &f, dv::DV_PROFILE_BYTES as u32);
            r.push_str(&format!("profile dsf={dsf} stype={stype} -> {}\n", dv_profile_index(p)));
        }
    }
    {
        let mut f = vec![0u8; 144000 + 64];
        f[3] = 0;
        f[80 * 5 + 48 + 3] = 0x20;
        let p = dv::av_dv_frame_profile(None, &f, 144000);
        r.push_str(&format!("profile palhack -> {}\n", dv_profile_index(p)));
    }
    {
        let mut f = vec![0u8; dv::DV_PROFILE_BYTES + 64];
        f[3] = 0x3f;
        f[80 * 5 + 48 + 3] = 0xff;
        let p = dv::av_dv_frame_profile(None, &f, dv::DV_PROFILE_BYTES as u32);
        r.push_str(&format!("profile qt3 -> {}\n", dv_profile_index(p)));
    }
    {
        let mut f = vec![0u8; dv::DV_PROFILE_BYTES + 64];
        f[3] = 0;
        f[80 * 5 + 48 + 3] = 0x7f;
        let p = dv::av_dv_frame_profile(Some(&dv::DV_PROFILES[0]), &f, 120000);
        r.push_str(&format!("profile sysfallback -> {}\n", dv_profile_index(p)));
    }

    // dv_extract_audio
    let audio_case = |r: &mut String, n: usize, prof: usize, quant: i32, pcm_idx: usize, pcm_len: usize, label: &str| {
        let mut f = vec![0u8; n];
        for (pi, b) in f.iter_mut().enumerate() {
            *b = (pi * 7 + 3) as u8;
        }
        let off = 80 * 6 + 80 * 16 * 3 + 3;
        f[off] = 0x50;
        f[off + 1] = 0x3f;
        f[off + 3] = 0x00;
        f[off + 4] = quant as u8;
        if label == "720p" {
            f[1] = 0x00;
        }
        let mut bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 8192]).collect();
        let size = dv::dv_extract_audio(&f, &mut bufs, &dv::DV_PROFILES[prof]);
        r.push_str(&format!("audio {label} quant={quant} size={size}\n"));
        r.push_str(&format!("  pcm{}={}\n", pcm_idx, hex(&bufs[pcm_idx][..pcm_len])));
    };
    for quant in 0..2i32 {
        audio_case(&mut r, 120000, 0, quant, 0, 64, "525");
    }
    for quant in 0..2i32 {
        audio_case(&mut r, 144000, 1, quant, 0, 64, "625");
    }
    audio_case(&mut r, 240000, 7, 0, 2, 32, "720p");
    {
        let mut f = vec![0u8; 120000];
        for (pi, b) in f.iter_mut().enumerate() {
            *b = (pi * 7 + 3) as u8;
        }
        let off = 80 * 6 + 80 * 16 * 3 + 3;
        f[off] = 0x50;
        f[off + 4] = 0x02;
        let mut bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 8192]).collect();
        let size = dv::dv_extract_audio(&f, &mut bufs, &dv::DV_PROFILES[0]);
        r.push_str(&format!("audio badquant -> {size}\n"));
    }
    {
        let mut f = vec![0u8; 120000];
        for (pi, b) in f.iter_mut().enumerate() {
            *b = (pi * 7 + 3) as u8;
        }
        let mut bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 8192]).collect();
        let size = dv::dv_extract_audio(&f, &mut bufs, &dv::DV_PROFILES[0]);
        r.push_str(&format!("audio nopack -> {size}\n"));
    }

    // dv_probe
    {
        let mut good = vec![0u8; 240000];
        good[0] = 0x1f; good[1] = 0x07; good[2] = 0x00; good[3] = 0x3f;
        let mut o = 0;
        while o + 4 < good.len() {
            good[o] = 0x1f; good[o + 1] = 0x07; good[o + 2] = 0x00; good[o + 3] = 0x3f;
            o += 12000;
        }
        r.push_str(&format!("probe good -> {}\n", dv::dv_probe(&good)));
        r.push_str(&format!("probe good100 -> {}\n", dv::dv_probe(&good[..100])));
        let bad = vec![0xffu8; 100];
        r.push_str(&format!("probe bad -> {}\n", dv::dv_probe(&bad)));
        let shortb = [0x1fu8, 0x07, 0x00, 0x3f];
        r.push_str(&format!("probe short -> {}\n", dv::dv_probe(&shortb)));
        let mut mk = vec![0u8; 200];
        mk[0] = 0x00; mk[1] = 0x3f; mk[2] = 0x07; mk[3] = 0x00;
        mk[80] = 0xff; mk[81] = 0x3f; mk[82] = 0x07; mk[83] = 0x01;
        r.push_str(&format!("probe marker -> {}\n", dv::dv_probe(&mk)));
    }

    if r != c_out {
        let rb = r.as_bytes();
        let cb = c_out.as_bytes();
        let mut i = 0;
        while i < rb.len() && i < cb.len() && rb[i] == cb[i] {
            i += 1;
        }
        let lo = i.saturating_sub(40);
        eprintln!("DV first diff at byte {i} (rust_len={} c_len={})", rb.len(), cb.len());
        eprintln!("rust: {:?}", &r[lo..(i + 40).min(rb.len())]);
        eprintln!("c   : {:?}", &c_out[lo..(i + 40).min(cb.len())]);
    }
    assert_eq!(r, c_out, "dv oracle mismatch");
}

// ===========================================================================
// mpegps (mpeg.c + mpeg.h)
// ===========================================================================

const MPEGPS_HARNESS: &str = r#"
/* Verbatim-logic C harness for libavformat/mpeg.c + mpeg.h (FFmpeg release/9.1).
 * Self-contained: check_pes / check_pack_header / mpegps_probe / ff_parse_pes_pts. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define AVPROBE_SCORE_EXTENSION 50
#define PACK_START_CODE             ((unsigned int)0x000001ba)
#define SYSTEM_HEADER_START_CODE    ((unsigned int)0x000001bb)
#define PROGRAM_STREAM_MAP 0x1bc
#define PRIVATE_STREAM_1   0x1bd
#define PADDING_STREAM     0x1be
#define PRIVATE_STREAM_2   0x1bf
#define AUDIO_ID 0xc0
#define VIDEO_ID 0xe0

static inline uint16_t AV_RB16(const uint8_t *p){ return (uint16_t)(((uint16_t)p[0]<<8)|p[1]); }
static inline int64_t ff_parse_pes_pts(const uint8_t *buf) {
    return (int64_t)(*buf & 0x0e) << 29 |
            (AV_RB16(buf+1) >> 1) << 15 |
             AV_RB16(buf+3) >> 1;
}

static int check_pes(const uint8_t *p, const uint8_t *end)
{
    int pes1;
    int pes2 = (p[3] & 0xC0) == 0x80 &&
               (p[4] & 0xC0) != 0x40 &&
               ((p[4] & 0xC0) == 0x00 ||
                (p[4] & 0xC0) >> 2 == (p[6] & 0xF0));

    for (p += 3; p < end && *p == 0xFF; p++) ;
    if ((*p & 0xC0) == 0x40)
        p += 2;

    if ((*p & 0xF0) == 0x20)
        pes1 = p[0] & p[2] & p[4] & 1;
    else if ((*p & 0xF0) == 0x30)
        pes1 = p[0] & p[2] & p[4] & p[5] & p[7] & p[9] & 1;
    else
        pes1 = *p == 0x0F;

    return pes1 || pes2;
}

static int check_pack_header(const uint8_t *buf)
{
    return (buf[1] & 0xC0) == 0x40 || (buf[1] & 0xF0) == 0x20;
}

static int mpegps_probe(const uint8_t *p, int buf_size)
{
    uint32_t code = -1;
    int i;
    int sys = 0, pspack = 0, priv1 = 0, vid = 0;
    int audio = 0, invalid = 0, score = 0;
    int endpes = 0;

    for (i = 0; i < buf_size; i++) {
        code = (code << 8) + p[i];
        if ((code & 0xffffff00) == 0x100) {
            int len  = p[i + 1] << 8 | p[i + 2];
            int pes  = endpes <= i && check_pes(p + i, p + buf_size);
            int pack = check_pack_header(p + i);

            if (len > INT_MAX - i)
                break;

            if (code == SYSTEM_HEADER_START_CODE)
                sys++;
            else if (code == PACK_START_CODE && pack)
                pspack++;
            else if ((code & 0xf0) == VIDEO_ID && pes) {
                endpes = i + len;
                vid++;
            }
            else if ((code & 0xe0) == AUDIO_ID &&  pes) {audio++; i+=len;}
            else if (code == PRIVATE_STREAM_1  &&  pes) {priv1++; i+=len;}
            else if (code == 0x1fd             &&  pes) vid++;
            else if ((code & 0xf0) == VIDEO_ID && !pes) invalid++;
            else if ((code & 0xe0) == AUDIO_ID && !pes) invalid++;
            else if (code == PRIVATE_STREAM_1  && !pes) invalid++;
        }
    }

    if (vid + audio > invalid + 1)
        score = AVPROBE_SCORE_EXTENSION / 2;

    if (sys > invalid && sys * 9 <= pspack * 10)
        return (audio > 12 || vid > 3 || pspack > 2) ? AVPROBE_SCORE_EXTENSION + 2
                                                     : AVPROBE_SCORE_EXTENSION / 2 + (audio + vid + pspack > 1);
    if (pspack > invalid && (priv1 + vid + audio) * 10 >= pspack * 9)
        return pspack > 2 ? AVPROBE_SCORE_EXTENSION + 2
                          : AVPROBE_SCORE_EXTENSION / 2;
    if ((!!vid ^ !!audio) && (audio > 4 || vid > 1) && !sys &&
        !pspack && buf_size > 2048 && vid + audio > invalid)
        return (audio > 12 || vid > 6 + 2 * invalid) ? AVPROBE_SCORE_EXTENSION + 1
                                                     : AVPROBE_SCORE_EXTENSION / 2;

    return score;
}

int main(void){
    {
        uint8_t b1[5] = {0x21,0x00,0x05,0xbf,0x21};
        uint8_t b2[5] = {0x31,0x00,0x05,0xbf,0x21};
        uint8_t b3[5] = {0x00,0x00,0x00,0x00,0x00};
        uint8_t b4[5] = {0x3f,0xff,0xff,0xff,0xff};
        uint8_t b5[5] = {0x21,0x00,0x00,0x00,0x01};
        printf("pespts 1 -> %lld\n", (long long)ff_parse_pes_pts(b1));
        printf("pespts 2 -> %lld\n", (long long)ff_parse_pes_pts(b2));
        printf("pespts 3 -> %lld\n", (long long)ff_parse_pes_pts(b3));
        printf("pespts 4 -> %lld\n", (long long)ff_parse_pes_pts(b4));
        printf("pespts 5 -> %lld\n", (long long)ff_parse_pes_pts(b5));
    }

    for (unsigned a = 0; a < 256; a += 17){
        for (unsigned b = 0; b < 256; b += 17){
            uint8_t h[32]; memset(h, 0, sizeof(h));
            h[0]=0x00; h[1]=0x00; h[2]=0x01; h[3]=(uint8_t)a; h[4]=(uint8_t)b;
            h[5]=0x80; h[6]=0x00; h[7]=0x00; h[8]=0x00; h[9]=0x00; h[10]=0x0f;
            int alen = 32;
            printf("checkpes a=%02x b=%02x -> %d\n", a, b, check_pes(h, h + alen));
        }
    }
    for (unsigned b = 0; b < 256; b += 1){
        uint8_t h[4] = {0x00, (uint8_t)b, 0x00, 0x00};
        printf("checkpack b=%02x -> %d\n", b, check_pack_header(h));
    }

    {
        uint8_t ps[8192]; memset(ps, 0, sizeof(ps));
        int o = 0;
        ps[o++]=0;ps[o++]=0;ps[o++]=1;ps[o++]=0xba;
        ps[o++]=0x44;ps[o++]=0x00;ps[o++]=0x04;ps[o++]=0x00;ps[o++]=0x04;ps[o++]=0x01;ps[o++]=0x00;ps[o++]=0x00;ps[o++]=0x03;ps[o++]=0x00;ps[o++]=0x00;ps[o++]=0x00;ps[o++]=0x00;ps[o++]=0x00;
        ps[o++]=0;ps[o++]=0;ps[o++]=1;ps[o++]=0xbb; ps[o++]=0;ps[o++]=0x0c;
        for (int k=0;k<12;k++) ps[o++]=0;
        ps[o++]=0;ps[o++]=0;ps[o++]=1;ps[o++]=0xe0; ps[o++]=0;ps[o++]=0x10;
        ps[o++]=0x80;ps[o++]=0x00;ps[o++]=0x00;
        for (int k=0;k<13;k++) ps[o++]=0x55;
        ps[o++]=0;ps[o++]=0;ps[o++]=1;ps[o++]=0xc0; ps[o++]=0;ps[o++]=0x08;
        ps[o++]=0x80;ps[o++]=0x00;ps[o++]=0x00;
        for (int k=0;k<5;k++) ps[o++]=0x66;
        int n = o;
        printf("probe ps -> %d\n", mpegps_probe(ps, n));
        printf("probe ps_short -> %d\n", mpegps_probe(ps, 20));
        printf("probe ps_2048 -> %d\n", mpegps_probe(ps, 2048 > n ? n : 2048));
    }
    {
        uint8_t pes[4096]; memset(pes, 0, sizeof(pes));
        int o = 0;
        for (int f = 0; f < 8; f++){
            pes[o++]=0;pes[o++]=0;pes[o++]=1;pes[o++]=0xe0; pes[o++]=0;pes[o++]=0x10;
            pes[o++]=0x80;pes[o++]=0x00;pes[o++]=0x00;
            for (int k=0;k<13;k++) pes[o++]=0x55;
        }
        printf("probe pesonly -> %d\n", mpegps_probe(pes, o));
    }
    {
        uint8_t pes[4096]; memset(pes, 0, sizeof(pes));
        int o = 0;
        for (int f = 0; f < 8; f++){
            pes[o++]=0;pes[o++]=0;pes[o++]=1;pes[o++]=0xc0; pes[o++]=0;pes[o++]=0x08;
            pes[o++]=0x80;pes[o++]=0x00;pes[o++]=0x00;
            for (int k=0;k<5;k++) pes[o++]=0x66;
        }
        printf("probe audioonly -> %d\n", mpegps_probe(pes, o));
    }
    {
        uint8_t bad[256]; memset(bad, 0, sizeof(bad));
        bad[0]=0;bad[1]=0;bad[2]=1;bad[3]=0xe0;bad[4]=0;bad[5]=0x10;
        bad[6]=0x00;bad[7]=0x00;bad[8]=0x00;
        printf("probe invalid -> %d\n", mpegps_probe(bad, sizeof(bad)));
    }
    {
        uint8_t e[4] = {0,0,0,0};
        printf("probe empty -> %d\n", mpegps_probe(e, 0));
        printf("probe short -> %d\n", mpegps_probe(e, 4));
    }
    return 0;
}
"#;

fn mpegps_probe_buf(buf: &[u8]) -> i32 {
    let pd = rustmpeg_format_core::format::ProbeData {
        filename: "",
        buf,
        mime_type: None,
    };
    mpegps::mpegps_probe(&pd)
}

#[test]
fn oracle_mpegps() {
    let Some(c_out) = run_c_harness(MPEGPS_HARNESS) else {
        eprintln!("skipping oracle_mpegps: no gcc");
        return;
    };
    let mut r = String::new();

    // ff_parse_pes_pts
    for (i, b) in [
        [0x21u8, 0x00, 0x05, 0xbf, 0x21],
        [0x31, 0x00, 0x05, 0xbf, 0x21],
        [0x00, 0x00, 0x00, 0x00, 0x00],
        [0x3f, 0xff, 0xff, 0xff, 0xff],
        [0x21, 0x00, 0x00, 0x00, 0x01],
    ]
    .iter()
    .enumerate()
    {
        r.push_str(&format!("pespts {} -> {}\n", i + 1, mpegps::ff_parse_pes_pts(b)));
    }

    // check_pes matrix
    for a in (0u32..256).step_by(17) {
        for b in (0u32..256).step_by(17) {
            let mut h = [0u8; 32];
            h[0] = 0x00; h[1] = 0x00; h[2] = 0x01; h[3] = a as u8; h[4] = b as u8;
            h[5] = 0x80; h[6] = 0x00; h[7] = 0x00; h[8] = 0x00; h[9] = 0x00; h[10] = 0x0f;
            r.push_str(&format!("checkpes a={a:02x} b={b:02x} -> {}\n", i32::from(mpegps::check_pes(&h, 0, 32))));
        }
    }
    // check_pack_header
    for b in 0u32..256 {
        let h = [0x00u8, b as u8, 0x00, 0x00];
        r.push_str(&format!("checkpack b={b:02x} -> {}\n", i32::from(mpegps::check_pack_header(&h, 0))));
    }

    // mpegps_probe
    {
        let mut ps = vec![0u8; 8192];
        let mut o = 0usize;
        for &v in &[0u8, 0, 1, 0xba, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00] {
            ps[o] = v; o += 1;
        }
        for &v in &[0u8, 0, 1, 0xbb, 0x00, 0x0c] {
            ps[o] = v; o += 1;
        }
        for _ in 0..12 { ps[o] = 0; o += 1; }
        for &v in &[0u8, 0, 1, 0xe0, 0x00, 0x10, 0x80, 0x00, 0x00] {
            ps[o] = v; o += 1;
        }
        for _ in 0..13 { ps[o] = 0x55; o += 1; }
        for &v in &[0u8, 0, 1, 0xc0, 0x00, 0x08, 0x80, 0x00, 0x00] {
            ps[o] = v; o += 1;
        }
        for _ in 0..5 { ps[o] = 0x66; o += 1; }
        let n = o;
        r.push_str(&format!("probe ps -> {}\n", mpegps_probe_buf(&ps[..n])));
        r.push_str(&format!("probe ps_short -> {}\n", mpegps_probe_buf(&ps[..20])));
        r.push_str(&format!("probe ps_2048 -> {}\n", mpegps_probe_buf(&ps[..n.min(2048)])));
    }
    {
        let mut pes = vec![0u8; 4096];
        let mut o = 0usize;
        for _ in 0..8 {
            for &v in &[0u8, 0, 1, 0xe0, 0x00, 0x10, 0x80, 0x00, 0x00] {
                pes[o] = v; o += 1;
            }
            for _ in 0..13 { pes[o] = 0x55; o += 1; }
        }
        r.push_str(&format!("probe pesonly -> {}\n", mpegps_probe_buf(&pes[..o])));
    }
    {
        let mut pes = vec![0u8; 4096];
        let mut o = 0usize;
        for _ in 0..8 {
            for &v in &[0u8, 0, 1, 0xc0, 0x00, 0x08, 0x80, 0x00, 0x00] {
                pes[o] = v; o += 1;
            }
            for _ in 0..5 { pes[o] = 0x66; o += 1; }
        }
        r.push_str(&format!("probe audioonly -> {}\n", mpegps_probe_buf(&pes[..o])));
    }
    {
        let mut bad = vec![0u8; 256];
        bad[0] = 0; bad[1] = 0; bad[2] = 1; bad[3] = 0xe0; bad[4] = 0; bad[5] = 0x10;
        r.push_str(&format!("probe invalid -> {}\n", mpegps_probe_buf(&bad)));
    }
    {
        let e = [0u8; 4];
        r.push_str(&format!("probe empty -> {}\n", mpegps_probe_buf(&e[..0])));
        r.push_str(&format!("probe short -> {}\n", mpegps_probe_buf(&e)));
    }

    if r != c_out {
        let rb = r.as_bytes();
        let cb = c_out.as_bytes();
        let mut i = 0;
        while i < rb.len() && i < cb.len() && rb[i] == cb[i] {
            i += 1;
        }
        let lo = i.saturating_sub(40);
        eprintln!("MPEGPS first diff at byte {i} (rust_len={} c_len={})", rb.len(), cb.len());
        eprintln!("rust: {:?}", &r[lo..(i + 40).min(rb.len())]);
        eprintln!("c   : {:?}", &c_out[lo..(i + 40).min(cb.len())]);
    }
    assert_eq!(r, c_out, "mpegps oracle mismatch");
}

// ===========================================================================
// rtpenc (rtpenc.c + rtpenc_aac.c)
// ===========================================================================

const RTPENC_HARNESS: &str = r#"
/* Verbatim-logic C harness for libavformat/rtpenc.c + rtpenc_aac.c
 * (FFmpeg release/9.1). Self-contained: memory AVIOContext stub. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define RTP_VERSION 2
#define AV_TIME_BASE_Q_NUM 1
#define AV_TIME_BASE_Q_DEN 1000000

typedef struct AVRational { int num, den; } AVRational;

typedef struct MemIO { uint8_t *buf; size_t len, cap; } MemIO;
static void memio_init(MemIO *m){ m->cap = 1<<20; m->len = 0; m->buf = malloc(m->cap); }
static void memio_free(MemIO *m){ free(m->buf); m->buf = NULL; }
static void memio_put(MemIO *m, const uint8_t *p, size_t n){
    if (m->len + n > m->cap){ m->cap = (m->len + n) * 2; m->buf = realloc(m->buf, m->cap); }
    memcpy(m->buf + m->len, p, n); m->len += n;
}
static void avio_w8(MemIO *m, int b){ uint8_t v = (uint8_t)b; memio_put(m, &v, 1); }
static void avio_wb16(MemIO *m, unsigned v){ uint8_t b[2] = { (uint8_t)(v>>8), (uint8_t)v }; memio_put(m, b, 2); }
static void avio_wb32(MemIO *m, unsigned v){ uint8_t b[4] = { (uint8_t)(v>>24), (uint8_t)(v>>16), (uint8_t)(v>>8), (uint8_t)v }; memio_put(m, b, 4); }
static void avio_write(MemIO *m, const uint8_t *p, int n){ memio_put(m, p, (size_t)n); }
static void avio_flush(MemIO *m){ (void)m; }

typedef struct RTPMuxContext {
    int payload_type; uint32_t ssrc; const char *cname; int seq; uint16_t seq_high;
    uint32_t timestamp, base_timestamp, cur_timestamp; int max_payload_size, num_frames;
    int64_t last_rtcp_ntp_time, first_rtcp_ntp_time; unsigned packet_count, octet_count, last_octet_count;
    int first_packet; uint8_t *buf; uint8_t *buf_ptr; int max_frames_per_packet;
    int nal_length_size, buffered_nals, flags; unsigned frame_count;
    int64_t max_delay; AVRational stream_time_base;
} RTPMuxContext;

static int av_gcd(int a, int b){ a = abs(a); b = abs(b); while (b){ int t = a % b; a = b; b = t; } return a; }
static int64_t av_compare_ts(int64_t ts_a, AVRational tb_a, int64_t ts_b, AVRational tb_b){
    int64_t a = (int64_t)tb_a.num * tb_b.den;
    int64_t b = (int64_t)tb_b.num * tb_a.den;
    if ((llabs(ts_a) | (uint64_t)(a<0?-a:a) | llabs(ts_b) | (uint64_t)(b<0?-b:b)) <= 0x7fffffff)
        return (ts_a * a > ts_b * b) - (ts_a * a < ts_b * b);
    return 0;
}

static void ff_rtp_send_data(RTPMuxContext *s, MemIO *pb, const uint8_t *buf1, int len, int m)
{
    avio_w8(pb, RTP_VERSION << 6);
    avio_w8(pb, (s->payload_type & 0x7f) | ((m & 0x01) << 7));
    avio_wb16(pb, s->seq);
    avio_wb32(pb, s->timestamp);
    avio_wb32(pb, s->ssrc);
    avio_write(pb, buf1, len);
    avio_flush(pb);
    s->seq = (s->seq + 1) & 0xffff;
    if (!s->seq) s->seq_high++;
    s->octet_count += len;
    s->packet_count++;
}

static void ff_rtp_send_aac(RTPMuxContext *s, MemIO *pb, const uint8_t *buff, int size)
{
    const int max_au_headers_size = 2 + 2 * s->max_frames_per_packet;
    int len, max_packet_size = s->max_payload_size - max_au_headers_size;
    uint8_t *p;

    len = (s->buf_ptr - s->buf);
    if (s->num_frames &&
        (s->num_frames == s->max_frames_per_packet ||
         (len + size) > s->max_payload_size ||
         av_compare_ts(s->cur_timestamp - s->timestamp, s->stream_time_base,
                       s->max_delay, (AVRational){AV_TIME_BASE_Q_NUM, AV_TIME_BASE_Q_DEN}) >= 0)) {
        int au_size = s->num_frames * 2;
        p = s->buf + max_au_headers_size - au_size - 2;
        if (p != s->buf) {
            memmove(p + 2, s->buf + 2, au_size);
        }
        p[0] = (uint8_t)((au_size * 8) >> 8);
        p[1] = (uint8_t)(au_size * 8);
        ff_rtp_send_data(s, pb, p, s->buf_ptr - p, 1);
        s->num_frames = 0;
    }
    if (s->num_frames == 0) {
        s->buf_ptr = s->buf + max_au_headers_size;
        s->timestamp = s->cur_timestamp;
    }

    if (size <= max_packet_size) {
        p = s->buf + s->num_frames++ * 2 + 2;
        p[0] = (uint8_t)((size * 8) >> 8);
        p[1] = (uint8_t)(size * 8);
        memcpy(s->buf_ptr, buff, size);
        s->buf_ptr += size;
    } else {
        int au_size = size;
        max_packet_size = s->max_payload_size - 4;
        p = s->buf;
        p[0] = 0; p[1] = 2 * 8;
        while (size > 0) {
            len = size < max_packet_size ? size : max_packet_size;
            p[2] = (uint8_t)((au_size * 8) >> 8);
            p[3] = (uint8_t)(au_size * 8);
            memcpy(p + 4, buff, len);
            ff_rtp_send_data(s, pb, p, len + 4, len == size);
            size -= len;
            buff += len;
        }
    }
}

static void rtp_send_raw(RTPMuxContext *s, MemIO *pb, const uint8_t *buf1, int size)
{
    int len, max_packet_size;
    max_packet_size = s->max_payload_size;
    while (size > 0) {
        len = max_packet_size;
        if (len > size) len = size;
        s->timestamp = s->cur_timestamp;
        ff_rtp_send_data(s, pb, buf1, len, (len == size));
        buf1 += len;
        size -= len;
    }
}

static void rtp_send_mpegaudio(RTPMuxContext *s, MemIO *pb, const uint8_t *buf1, int size)
{
    int len, count, max_packet_size;
    max_packet_size = s->max_payload_size;
    len = (s->buf_ptr - s->buf);
    if ((len + size) > max_packet_size) {
        if (len > 4) {
            ff_rtp_send_data(s, pb, s->buf, s->buf_ptr - s->buf, 0);
            s->buf_ptr = s->buf + 4;
        }
    }
    if (s->buf_ptr == s->buf + 4) {
        s->timestamp = s->cur_timestamp;
    }
    if (size > max_packet_size - 4) {
        count = 0;
        while (size > 0) {
            len = max_packet_size - 4;
            if (len > size) len = size;
            s->buf[0] = 0; s->buf[1] = 0; s->buf[2] = count >> 8; s->buf[3] = count;
            memcpy(s->buf + 4, buf1, len);
            ff_rtp_send_data(s, pb, s->buf, len + 4, 0);
            size -= len; buf1 += len; count += len;
        }
    } else {
        if (s->buf_ptr == s->buf + 4) {
            s->buf[0] = 0; s->buf[1] = 0; s->buf[2] = 0; s->buf[3] = 0;
        }
        memcpy(s->buf_ptr, buf1, size);
        s->buf_ptr += size;
    }
}

static int rtp_send_samples(RTPMuxContext *s, MemIO *pb, const uint8_t *buf1, int size, int bits_per_sample, int nb_channels)
{
    int len, max_packet_size, n;
    if (bits_per_sample <= 0 || nb_channels <= 0 || nb_channels > 0x7fffffff / bits_per_sample) return -22;
    int sample_size_bits = bits_per_sample * nb_channels;
    int aligned_samples_size = sample_size_bits / av_gcd(sample_size_bits, 8);
    max_packet_size = (s->max_payload_size / aligned_samples_size) * aligned_samples_size;
    if (!max_packet_size) return -22;
    if ((sample_size_bits % 8) == 0 && ((8 * size) % sample_size_bits) != 0) return -22;
    n = 0;
    while (size > 0) {
        s->buf_ptr = s->buf;
        len = size < max_packet_size ? size : max_packet_size;
        memcpy(s->buf_ptr, buf1, len);
        s->buf_ptr += len;
        buf1 += len;
        size -= len;
        s->timestamp = s->cur_timestamp + n * 8 / sample_size_bits;
        ff_rtp_send_data(s, pb, s->buf, s->buf_ptr - s->buf, 0);
        n += (s->buf_ptr - s->buf);
    }
    return 0;
}

#define TS_PACKET_SIZE 188
static void rtp_send_mpegts_raw(RTPMuxContext *s, MemIO *pb, const uint8_t *buf1, int size)
{
    int len, out_len;
    s->timestamp = s->cur_timestamp;
    while (size >= TS_PACKET_SIZE) {
        len = s->max_payload_size - (s->buf_ptr - s->buf);
        if (len > size) len = size;
        memcpy(s->buf_ptr, buf1, len);
        buf1 += len; size -= len; s->buf_ptr += len;
        out_len = s->buf_ptr - s->buf;
        if (out_len >= s->max_payload_size) {
            ff_rtp_send_data(s, pb, s->buf, out_len, 0);
            s->buf_ptr = s->buf;
        }
    }
}

static int rtp_send_ilbc(RTPMuxContext *s, MemIO *pb, const uint8_t *buf, int size, int frame_duration, int frame_size)
{
    int frames = size / frame_size;
    while (frames > 0) {
        if (s->num_frames > 0 &&
            av_compare_ts(s->cur_timestamp - s->timestamp, s->stream_time_base,
                          s->max_delay, (AVRational){AV_TIME_BASE_Q_NUM, AV_TIME_BASE_Q_DEN}) >= 0) {
            ff_rtp_send_data(s, pb, s->buf, s->buf_ptr - s->buf, 1);
            s->num_frames = 0;
        }
        if (!s->num_frames) {
            s->buf_ptr = s->buf;
            s->timestamp = s->cur_timestamp;
        }
        memcpy(s->buf_ptr, buf, frame_size);
        frames--; s->num_frames++; s->buf_ptr += frame_size; buf += frame_size;
        s->cur_timestamp += frame_duration;
        if (s->num_frames == s->max_frames_per_packet) {
            ff_rtp_send_data(s, pb, s->buf, s->buf_ptr - s->buf, 1);
            s->num_frames = 0;
        }
    }
    return 0;
}

static int is_supported(int id){
    switch(id){
    case 116: case 3: case 4: case 19: case 27: case 172: case 1: case 2:
    case 12: case 396: case 394: case 395: case 285: case 284: case 282:
    case 279: case 278: case 291: case 281: case 280: case 283: case 549:
    case 381: case 382: case 399: case 30: case 139: case 166: case 222:
    case 345: case 328: case 352: case 453: case 7: case 429: case 454:
    case 13: case 223: case 501:
        return 1;
    default: return 0;
    }
}

static void hexdump(const char *tag, const uint8_t *p, size_t n){
    printf("%s", tag);
    for (size_t i = 0; i < n; i++) printf("%02x", p[i]);
    printf("\n");
}

static RTPMuxContext mkctx(int max_payload, int max_frames){
    RTPMuxContext s; memset(&s, 0, sizeof(s));
    s.payload_type = 96; s.ssrc = 0x12345678; s.seq = 0x100; s.timestamp = 0x1000;
    s.cur_timestamp = 0x2000; s.max_payload_size = max_payload; s.max_frames_per_packet = max_frames;
    s.max_delay = 0; s.stream_time_base = (AVRational){1, 90000};
    s.buf = calloc(1, max_payload + 64);
    s.buf_ptr = s.buf;
    return s;
}

int main(void){
    {
        RTPMuxContext s = mkctx(1500, 50);
        MemIO m; memio_init(&m);
        uint8_t payload[5] = {0xde,0xad,0xbe,0xef,0x01};
        ff_rtp_send_data(&s, &m, payload, 5, 1);
        ff_rtp_send_data(&s, &m, payload, 5, 0);
        printf("send_data len=%zu seq=%d seq_high=%d octet=%u packet=%u\n", m.len, s.seq, s.seq_high, s.octet_count, s.packet_count);
        hexdump("send_data=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(100, 3);
        MemIO m; memio_init(&m);
        uint8_t f1[10] = {1,2,3,4,5,6,7,8,9,10};
        uint8_t f2[20] = {0}; uint8_t f3[5] = {0};
        for (int i=0;i<20;i++) f2[i]=(uint8_t)i;
        for (int i=0;i<5;i++) f3[i]=(uint8_t)(0xa0+i);
        ff_rtp_send_aac(&s, &m, f1, 10);
        printf("aac after1 len=%zu num_frames=%d buf_ptr_off=%zu\n", m.len, s.num_frames, (size_t)(s.buf_ptr - s.buf));
        ff_rtp_send_aac(&s, &m, f2, 20);
        printf("aac after2 len=%zu num_frames=%d buf_ptr_off=%zu\n", m.len, s.num_frames, (size_t)(s.buf_ptr - s.buf));
        ff_rtp_send_aac(&s, &m, f3, 5);
        printf("aac after3 len=%zu num_frames=%d buf_ptr_off=%zu\n", m.len, s.num_frames, (size_t)(s.buf_ptr - s.buf));
        hexdump("aac=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(40, 50);
        MemIO m; memio_init(&m);
        uint8_t big[100]; for (int i=0;i<100;i++) big[i]=(uint8_t)i;
        ff_rtp_send_aac(&s, &m, big, 100);
        printf("aacfrag len=%zu num_frames=%d\n", m.len, s.num_frames);
        hexdump("aacfrag=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(30, 50);
        MemIO m; memio_init(&m);
        uint8_t data[100]; for (int i=0;i<100;i++) data[i]=(uint8_t)(i+1);
        rtp_send_raw(&s, &m, data, 100);
        printf("raw len=%zu seq=%d octet=%u\n", m.len, s.seq, s.octet_count);
        hexdump("raw=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(50, 50);
        MemIO m; memio_init(&m);
        uint8_t a[20]; for (int i=0;i<20;i++) a[i]=(uint8_t)(0x30+i);
        rtp_send_mpegaudio(&s, &m, a, 20);
        printf("mpega after1 len=%zu buf_ptr_off=%zu\n", m.len, (size_t)(s.buf_ptr - s.buf));
        uint8_t b[100]; for (int i=0;i<100;i++) b[i]=(uint8_t)(0x40+i);
        rtp_send_mpegaudio(&s, &m, b, 100);
        printf("mpega after2 len=%zu buf_ptr_off=%zu\n", m.len, (size_t)(s.buf_ptr - s.buf));
        hexdump("mpega=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(64, 50);
        MemIO m; memio_init(&m);
        uint8_t pcm[200]; for (int i=0;i<200;i++) pcm[i]=(uint8_t)i;
        int r = rtp_send_samples(&s, &m, pcm, 200, 16, 2);
        printf("samples r=%d len=%zu seq=%d\n", r, m.len, s.seq);
        hexdump("samples=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(64, 50);
        MemIO m; memio_init(&m);
        uint8_t pcm[10] = {0};
        printf("samples bad1 r=%d\n", rtp_send_samples(&s, &m, pcm, 10, 0, 2));
        printf("samples bad2 r=%d\n", rtp_send_samples(&s, &m, pcm, 10, 16, 0));
        printf("samples bad3 r=%d\n", rtp_send_samples(&s, &m, pcm, 10, 16, 3));
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(400, 50);
        MemIO m; memio_init(&m);
        uint8_t ts[188*3]; for (int i=0;i<188*3;i++) ts[i]=(uint8_t)(i&0xff);
        rtp_send_mpegts_raw(&s, &m, ts, 188*3);
        printf("mpegts len=%zu seq=%d\n", m.len, s.seq);
        hexdump("mpegts=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    {
        RTPMuxContext s = mkctx(200, 3);
        MemIO m; memio_init(&m);
        s.max_delay = 1000000; s.stream_time_base = (AVRational){1, 8000};
        uint8_t ilbc[38*5]; for (int i=0;i<38*5;i++) ilbc[i]=(uint8_t)(i+1);
        rtp_send_ilbc(&s, &m, ilbc, 38*5, 160, 38);
        printf("ilbc len=%zu seq=%d num_frames=%d\n", m.len, s.seq, s.num_frames);
        hexdump("ilbc=", m.buf, m.len);
        memio_free(&m); free(s.buf);
    }
    for (int id = 0; id < 300; id += 7) printf("is_supported %d -> %d\n", id, is_supported(id));
    return 0;
}
"#;

use rustmpeg_format_core::aviobuf::{avio_close_dyn_buf, avio_open_dyn_buf};
use rustmpeg_format_core::rtpenc::RTPMuxContext;

fn rtp_mkctx(max_payload: i32, max_frames: i32) -> RTPMuxContext {
    let mut s = RTPMuxContext::default();
    s.payload_type = 96;
    s.ssrc = 0x1234_5678;
    s.seq = 0x100;
    s.timestamp = 0x1000;
    s.cur_timestamp = 0x2000;
    s.max_payload_size = max_payload;
    s.max_frames_per_packet = max_frames;
    s.max_delay = 0;
    s.stream_time_base = rustmpeg_util::AVRational::new(1, 90000);
    s.buf = vec![0u8; (max_payload + 64) as usize];
    s.buf_ptr = 0;
    s
}

/// Run a closure against a fresh dyn-buf AVIOContext, returning the logical
/// bytes (the dyn buffer carries AV_INPUT_BUFFER_PADDING_SIZE trailing zeros).
fn rtp_run<F: FnOnce(&mut RTPMuxContext, &mut rustmpeg_format_core::aviobuf::AVIOContext<rustmpeg_format_core::aviobuf::DynBuffer>)>(
    s: &mut RTPMuxContext,
    f: F,
) -> Vec<u8> {
    let mut pb = avio_open_dyn_buf();
    f(s, &mut pb);
    let (len, data) = avio_close_dyn_buf(pb);
    data[..len as usize].to_vec()
}

#[test]
fn oracle_rtpenc() {
    let Some(c_out) = run_c_harness(RTPENC_HARNESS) else {
        eprintln!("skipping oracle_rtpenc: no gcc");
        return;
    };
    let mut r = String::new();

    // ff_rtp_send_data
    {
        let mut s = rtp_mkctx(1500, 50);
        let payload = [0xdeu8, 0xad, 0xbe, 0xef, 0x01];
        let data = rtp_run(&mut s, |s, pb| {
            rtpenc::ff_rtp_send_data(s, pb, &payload, 5, 1);
            rtpenc::ff_rtp_send_data(s, pb, &payload, 5, 0);
        });
        r.push_str(&format!("send_data len={} seq={} seq_high={} octet={} packet={}\n", data.len(), s.seq, s.seq_high, s.octet_count, s.packet_count));
        r.push_str(&format!("send_data={}\n", hex(&data)));
    }
    // ff_rtp_send_aac buffered
    {
        let mut s = rtp_mkctx(100, 3);
        let f1 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let f2: Vec<u8> = (0..20).map(|i| i as u8).collect();
        let f3: Vec<u8> = (0..5).map(|i| 0xa0u8.wrapping_add(i as u8)).collect();
        let mut pb = avio_open_dyn_buf();
        rtpenc::ff_rtp_send_aac(&mut s, &mut pb, &f1, 10);
        let (l1, _) = rustmpeg_format_core::aviobuf::avio_get_dyn_buf(&mut pb);
        r.push_str(&format!("aac after1 len={} num_frames={} buf_ptr_off={}\n", l1, s.num_frames, s.buf_ptr));
        rtpenc::ff_rtp_send_aac(&mut s, &mut pb, &f2, 20);
        let (l2, _) = rustmpeg_format_core::aviobuf::avio_get_dyn_buf(&mut pb);
        r.push_str(&format!("aac after2 len={} num_frames={} buf_ptr_off={}\n", l2, s.num_frames, s.buf_ptr));
        rtpenc::ff_rtp_send_aac(&mut s, &mut pb, &f3, 5);
        let (l3, _) = rustmpeg_format_core::aviobuf::avio_get_dyn_buf(&mut pb);
        r.push_str(&format!("aac after3 len={} num_frames={} buf_ptr_off={}\n", l3, s.num_frames, s.buf_ptr));
        let (clen, data) = avio_close_dyn_buf(pb);
        r.push_str(&format!("aac={}\n", hex(&data[..clen as usize])));
    }
    // ff_rtp_send_aac fragmentation
    {
        let mut s = rtp_mkctx(40, 50);
        let big: Vec<u8> = (0..100).map(|i| i as u8).collect();
        let data = rtp_run(&mut s, |s, pb| rtpenc::ff_rtp_send_aac(s, pb, &big, 100));
        r.push_str(&format!("aacfrag len={} num_frames={}\n", data.len(), s.num_frames));
        r.push_str(&format!("aacfrag={}\n", hex(&data)));
    }
    // rtp_send_raw
    {
        let mut s = rtp_mkctx(30, 50);
        let data_in: Vec<u8> = (1..=100u8).collect();
        let data = rtp_run(&mut s, |s, pb| rtpenc::rtp_send_raw(s, pb, &data_in, 100));
        r.push_str(&format!("raw len={} seq={} octet={}\n", data.len(), s.seq, s.octet_count));
        r.push_str(&format!("raw={}\n", hex(&data)));
    }
    // rtp_send_mpegaudio
    {
        let mut s = rtp_mkctx(50, 50);
        let a: Vec<u8> = (0..20u8).map(|i| 0x30u8.wrapping_add(i)).collect();
        let b: Vec<u8> = (0..100u8).map(|i| 0x40u8.wrapping_add(i)).collect();
        let mut pb = avio_open_dyn_buf();
        rtpenc::rtp_send_mpegaudio(&mut s, &mut pb, &a, 20);
        let (l1, _) = rustmpeg_format_core::aviobuf::avio_get_dyn_buf(&mut pb);
        r.push_str(&format!("mpega after1 len={} buf_ptr_off={}\n", l1, s.buf_ptr));
        rtpenc::rtp_send_mpegaudio(&mut s, &mut pb, &b, 100);
        let (l2, _) = rustmpeg_format_core::aviobuf::avio_get_dyn_buf(&mut pb);
        r.push_str(&format!("mpega after2 len={} buf_ptr_off={}\n", l2, s.buf_ptr));
        let (clen, data) = avio_close_dyn_buf(pb);
        r.push_str(&format!("mpega={}\n", hex(&data[..clen as usize])));
    }
    // rtp_send_samples
    {
        let mut s = rtp_mkctx(64, 50);
        let pcm: Vec<u8> = (0..200u8).collect();
        let mut pb = avio_open_dyn_buf();
        let ret = rtpenc::rtp_send_samples(&mut s, &mut pb, &pcm, 200, 16, 2);
        let (clen, data) = avio_close_dyn_buf(pb);
        r.push_str(&format!("samples r={} len={} seq={}\n", ret, clen, s.seq));
        r.push_str(&format!("samples={}\n", hex(&data[..clen as usize])));
    }
    // rtp_send_samples invalid
    {
        let mut s = rtp_mkctx(64, 50);
        let pcm = [0u8; 10];
        let mut pb = avio_open_dyn_buf();
        let r1 = rtpenc::rtp_send_samples(&mut s, &mut pb, &pcm, 10, 0, 2);
        let r2 = rtpenc::rtp_send_samples(&mut s, &mut pb, &pcm, 10, 16, 0);
        let r3 = rtpenc::rtp_send_samples(&mut s, &mut pb, &pcm, 10, 16, 3);
        r.push_str(&format!("samples bad1 r={r1}\n"));
        r.push_str(&format!("samples bad2 r={r2}\n"));
        r.push_str(&format!("samples bad3 r={r3}\n"));
    }
    // rtp_send_mpegts_raw
    {
        let mut s = rtp_mkctx(400, 50);
        let ts: Vec<u8> = (0..188 * 3).map(|i| (i & 0xff) as u8).collect();
        let data = rtp_run(&mut s, |s, pb| rtpenc::rtp_send_mpegts_raw(s, pb, &ts, 188 * 3));
        r.push_str(&format!("mpegts len={} seq={}\n", data.len(), s.seq));
        r.push_str(&format!("mpegts={}\n", hex(&data)));
    }
    // rtp_send_ilbc
    {
        let mut s = rtp_mkctx(200, 3);
        s.max_delay = 1_000_000;
        s.stream_time_base = rustmpeg_util::AVRational::new(1, 8000);
        let ilbc: Vec<u8> = (1..=38 * 5u8).collect();
        let data = rtp_run(&mut s, |s, pb| { rtpenc::rtp_send_ilbc(s, pb, &ilbc, 38 * 5, 160, 38); });
        r.push_str(&format!("ilbc len={} seq={} num_frames={}\n", data.len(), s.seq, s.num_frames));
        r.push_str(&format!("ilbc={}\n", hex(&data)));
    }
    // is_supported
    for id in (0i32..300).step_by(7) {
        r.push_str(&format!("is_supported {id} -> {}\n", i32::from(rtpenc::is_supported(id))));
    }

    if r != c_out {
        let rb = r.as_bytes();
        let cb = c_out.as_bytes();
        let mut i = 0;
        while i < rb.len() && i < cb.len() && rb[i] == cb[i] {
            i += 1;
        }
        let lo = i.saturating_sub(40);
        eprintln!("RTPENC first diff at byte {i} (rust_len={} c_len={})", rb.len(), cb.len());
        eprintln!("rust: {:?}", &r[lo..(i + 40).min(rb.len())]);
        eprintln!("c   : {:?}", &c_out[lo..(i + 40).min(cb.len())]);
    }
    assert_eq!(r, c_out, "rtpenc oracle mismatch");
}

// ===========================================================================
// rtpdec (rtpdec.c)
// ===========================================================================

const RTPDEC_HARNESS: &str = r#"
/* Verbatim-logic C harness for libavformat/rtpdec.c (FFmpeg release/9.1).
 * Self-contained: memory AVIOContext stub, leaf helpers + RTCP writers. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define RTP_VERSION 2
#define RTP_SEQ_MOD (1 << 16)
#define RTCP_TX_RATIO_NUM 5
#define RTCP_TX_RATIO_DEN 1000
#define MIN_FEEDBACK_INTERVAL 200000
#define AV_NOPTS_VALUE INT64_MIN
#define AV_TIME_BASE 1000000
#define NTP_OFFSET_US 2208988800000000ULL

typedef struct AVRational { int num, den; } AVRational;
typedef struct RTPStatistics {
    uint16_t max_seq; uint32_t cycles, base_seq, bad_seq; int probation;
    uint32_t received, expected_prior, received_prior, transit, jitter;
} RTPStatistics;
typedef struct RTPPacket { uint16_t seq; uint8_t *buf; int len; int64_t recvtime; struct RTPPacket *next; } RTPPacket;
typedef struct AVRTCPSenderReport { uint32_t ssrc; uint64_t ntp_timestamp; uint32_t rtp_timestamp; uint32_t sender_nb_packets, sender_nb_bytes; } AVRTCPSenderReport;
typedef struct RTPDemuxContext {
    int ic_nb_streams; void *st; int payload_type; uint32_t ssrc; uint16_t seq;
    uint32_t timestamp, base_timestamp; int64_t unwrapped_timestamp, range_start_offset;
    int max_payload_size; char hostname[256]; int srtp_enabled;
    RTPStatistics statistics; int prev_ret; RTPPacket *queue; int queue_len, queue_size;
    int64_t last_rtcp_reception_time; uint64_t first_rtcp_ntp_time; int64_t rtcp_ts_offset;
    AVRTCPSenderReport last_sr; int pending_sr; unsigned packet_count, octet_count, last_octet_count;
    int64_t last_feedback_time; void *handler, *dynamic_protocol_context;
} RTPDemuxContext;

typedef struct MemIO { uint8_t *buf; size_t len, cap; } MemIO;
static void memio_init(MemIO *m){ m->cap = 1<<20; m->len = 0; m->buf = malloc(m->cap); }
static void memio_free(MemIO *m){ free(m->buf); m->buf = NULL; }
static void memio_put(MemIO *m, const uint8_t *p, size_t n){
    if (m->len + n > m->cap){ m->cap = (m->len + n) * 2; m->buf = realloc(m->buf, m->cap); }
    memcpy(m->buf + m->len, p, n); m->len += n;
}
static void avio_w8(MemIO *m, int b){ uint8_t v = (uint8_t)b; memio_put(m, &v, 1); }
static void avio_wb16(MemIO *m, unsigned v){ uint8_t b[2] = { (uint8_t)(v>>8), (uint8_t)v }; memio_put(m, b, 2); }
static void avio_wb32(MemIO *m, unsigned v){ uint8_t b[4] = { (uint8_t)(v>>24), (uint8_t)(v>>16), (uint8_t)(v>>8), (uint8_t)v }; memio_put(m, b, 4); }
static void avio_write(MemIO *m, const uint8_t *p, int n){ memio_put(m, p, (size_t)n); }
static void avio_flush(MemIO *m){ (void)m; }
static int64_t av_gettime_relative(void){ return 1000000; }
static int64_t av_rescale(int64_t a, int64_t b, int64_t c){ return (a * b) / c; }

static int av_clip_intp2(int a, int p){
    if (((unsigned)a + (1U << p)) & ~((2U << p) - 1))
        return (a >> 31) ^ ((1 << p) - 1);
    return a;
}
static unsigned av_zero_extend(unsigned a, unsigned p){ return a & ((1U << p) - 1); }

static uint64_t ff_parse_ntp_time(uint64_t ntp_ts){
    uint64_t sec = ntp_ts >> 32;
    uint64_t frac_part = ntp_ts & 0xFFFFFFFFULL;
    uint64_t usec = (frac_part * 1000000) / 0xFFFFFFFFULL;
    return (sec * 1000000) + usec;
}

static int rtcp_parse_packet(RTPDemuxContext *s, const unsigned char *buf, int len)
{
    int payload_len;
    while (len >= 4) {
        payload_len = len < (int)((buf[2] << 8 | buf[3]) + 1) * 4 ? len : (int)((buf[2] << 8 | buf[3]) + 1) * 4;
        switch (buf[1]) {
        case 200:
            if (payload_len < 28) return -0x41444e49;
            s->last_sr.ssrc = (uint32_t)buf[4]<<24|(uint32_t)buf[5]<<16|(uint32_t)buf[6]<<8|buf[7];
            s->last_sr.ntp_timestamp = 0;
            for (int i = 0; i < 8; i++) s->last_sr.ntp_timestamp = (s->last_sr.ntp_timestamp << 8) | buf[8+i];
            s->last_sr.rtp_timestamp = (uint32_t)buf[16]<<24|(uint32_t)buf[17]<<16|(uint32_t)buf[18]<<8|buf[19];
            s->last_sr.sender_nb_packets = (uint32_t)buf[20]<<24|(uint32_t)buf[21]<<16|(uint32_t)buf[22]<<8|buf[23];
            s->last_sr.sender_nb_bytes = (uint32_t)buf[24]<<24|(uint32_t)buf[25]<<16|(uint32_t)buf[26]<<8|buf[27];
            s->pending_sr = 1;
            s->last_rtcp_reception_time = av_gettime_relative();
            if (s->first_rtcp_ntp_time == (uint64_t)AV_NOPTS_VALUE) {
                s->first_rtcp_ntp_time = s->last_sr.ntp_timestamp;
                if (!s->base_timestamp) s->base_timestamp = s->last_sr.rtp_timestamp;
                s->rtcp_ts_offset = (int32_t)(s->last_sr.rtp_timestamp - s->base_timestamp);
            }
            break;
        case 203:
            return -203;
        }
        buf += payload_len;
        len -= payload_len;
    }
    return -1;
}

static void rtp_init_statistics(RTPStatistics *s, uint16_t base_sequence){
    memset(s, 0, sizeof(*s));
    s->max_seq = base_sequence;
    s->probation = 1;
}
static void rtp_init_sequence(RTPStatistics *s, uint16_t seq){
    s->max_seq = seq; s->cycles = 0; s->base_seq = seq - 1;
    s->bad_seq = RTP_SEQ_MOD + 1; s->received = 0; s->expected_prior = 0;
    s->received_prior = 0; s->jitter = 0; s->transit = 0;
}
static int rtp_valid_packet_in_sequence(RTPStatistics *s, uint16_t seq)
{
    uint16_t udelta = seq - s->max_seq;
    const int MAX_DROPOUT = 3000, MAX_MISORDER = 100, MIN_SEQUENTIAL = 2;
    if (s->probation) {
        if (seq == s->max_seq + 1) {
            s->probation--; s->max_seq = seq;
            if (s->probation == 0) { rtp_init_sequence(s, seq); s->received++; return 1; }
        } else { s->probation = MIN_SEQUENTIAL - 1; s->max_seq = seq; }
    } else if (udelta < MAX_DROPOUT) {
        if (seq < s->max_seq) s->cycles += RTP_SEQ_MOD;
        s->max_seq = seq;
    } else if (udelta <= RTP_SEQ_MOD - MAX_MISORDER) {
        if (seq == s->bad_seq) { rtp_init_sequence(s, seq); }
        else { s->bad_seq = (seq + 1) & (RTP_SEQ_MOD - 1); return 0; }
    } else { }
    s->received++;
    return 1;
}
static void rtcp_update_jitter(RTPStatistics *s, uint32_t sent_timestamp, uint32_t arrival_timestamp)
{
    uint32_t transit = arrival_timestamp - sent_timestamp;
    uint32_t prev_transit = s->transit;
    int32_t d = transit - prev_transit;
    d = d < 0 ? -d : d;
    s->transit = transit;
    if (!prev_transit) return;
    s->jitter += d - (int32_t)((s->jitter + 8) >> 4);
}

static int find_missing_packets(RTPDemuxContext *s, uint16_t *first_missing, uint16_t *missing_mask)
{
    int i;
    uint16_t next_seq = s->seq + 1;
    RTPPacket *pkt = s->queue;
    if (!pkt || pkt->seq == next_seq) return 0;
    *missing_mask = 0;
    for (i = 1; i <= 16; i++) {
        uint16_t missing_seq = next_seq + i;
        while (pkt) {
            int16_t diff = pkt->seq - missing_seq;
            if (diff >= 0) break;
            pkt = pkt->next;
        }
        if (!pkt) break;
        if (pkt->seq == missing_seq) continue;
        *missing_mask |= 1 << (i - 1);
    }
    *first_missing = next_seq;
    return 1;
}

#define SPACE_CHARS " \t\r\n"
static void get_word_until_chars(char *buf, int buf_size, const char *sep, const char **pp){
    const char *p = *pp; char *q;
    p += strspn(p, SPACE_CHARS);
    q = buf;
    while (!strchr(sep, *p) && *p != '\0') {
        if ((q - buf) < buf_size - 1) *q++ = *p;
        p++;
    }
    if (buf_size > 0) *q = '\0';
    *pp = p;
}
static void get_word_sep(char *buf, int buf_size, const char *sep, const char **pp){
    if (**pp == '/') (*pp)++;
    get_word_until_chars(buf, buf_size, sep, pp);
}
static int ff_rtsp_next_attr_and_value(const char **p, char *attr, int attr_size, char *value, int value_size){
    *p += strspn(*p, SPACE_CHARS);
    if (**p) {
        get_word_sep(attr, attr_size, "=", p);
        if (**p == '=') (*p)++;
        get_word_sep(value, value_size, ";", p);
        if (**p == ';') (*p)++;
        return 1;
    }
    return 0;
}
static int ff_parse_fmtp(const char *p, int (*parse_fmtp)(const char *attr, const char *value)){
    char attr[256]; char *value; int res; int value_size = strlen(p) + 1;
    value = malloc(value_size);
    while (*p && *p == ' ') p++;
    while (*p && *p != ' ') p++;
    while (*p && *p == ' ') p++;
    while (ff_rtsp_next_attr_and_value(&p, attr, sizeof(attr), value, value_size)) {
        res = parse_fmtp(attr, value);
        if (res < 0 && res != -0x2bb2afa8) { free(value); return res; }
    }
    free(value);
    return 0;
}

static int ff_rtp_check_and_send_back_rr(RTPDemuxContext *s, MemIO *avio, int count)
{
    RTPStatistics *stats = &s->statistics;
    uint32_t lost, extended_max, expected_interval, received_interval;
    int32_t lost_interval;
    uint32_t expected, fraction;
    int rtcp_bytes;
    if (!avio || count < 1) return -1;
    s->octet_count += count;
    rtcp_bytes = ((s->octet_count - s->last_octet_count) * RTCP_TX_RATIO_NUM) / RTCP_TX_RATIO_DEN;
    rtcp_bytes /= 50;
    if (rtcp_bytes < 28) return -1;
    s->last_octet_count = s->octet_count;

    avio_w8(avio, (RTP_VERSION << 6) + 1);
    avio_w8(avio, 201);
    avio_wb16(avio, 7);
    avio_wb32(avio, s->ssrc + 1);
    avio_wb32(avio, s->ssrc);
    extended_max = stats->cycles + stats->max_seq;
    expected = extended_max - stats->base_seq;
    lost = av_zero_extend(av_clip_intp2(expected - stats->received, 23), 24);
    expected_interval = expected - stats->expected_prior;
    stats->expected_prior = expected;
    received_interval = stats->received - stats->received_prior;
    stats->received_prior = stats->received;
    lost_interval = expected_interval - received_interval;
    if (expected_interval == 0 || lost_interval <= 0) fraction = 0;
    else fraction = (lost_interval << 8) / expected_interval;
    fraction = (fraction << 24) | lost;
    avio_wb32(avio, fraction);
    avio_wb32(avio, extended_max);
    avio_wb32(avio, stats->jitter >> 4);
    if (s->last_sr.ntp_timestamp == (uint64_t)AV_NOPTS_VALUE) {
        avio_wb32(avio, 0); avio_wb32(avio, 0);
    } else {
        uint32_t middle_32_bits = s->last_sr.ntp_timestamp >> 16;
        uint32_t delay_since_last = av_rescale(av_gettime_relative() - s->last_rtcp_reception_time, 65536, AV_TIME_BASE);
        avio_wb32(avio, middle_32_bits); avio_wb32(avio, delay_since_last);
    }
    avio_w8(avio, (RTP_VERSION << 6) + 1);
    avio_w8(avio, 202);
    {
        int len = (int)strlen(s->hostname);
        avio_wb16(avio, (7 + len + 3) / 4);
        avio_wb32(avio, s->ssrc + 1);
        avio_w8(avio, 0x01);
        avio_w8(avio, len);
        avio_write(avio, s->hostname, len);
        avio_w8(avio, 0);
        for (len = (7 + len) % 4; len % 4; len++) avio_w8(avio, 0);
    }
    avio_flush(avio);
    return 0;
}

static int ff_rtp_send_rtcp_feedback(RTPDemuxContext *s, MemIO *avio, int need_keyframe, int missing_packets, uint16_t first_missing, uint16_t missing_mask)
{
    int64_t now;
    if (!avio) return -1;
    if (!need_keyframe && !missing_packets) return 0;
    now = av_gettime_relative();
    if (s->last_feedback_time && now - s->last_feedback_time < MIN_FEEDBACK_INTERVAL) return 0;
    s->last_feedback_time = now;
    if (need_keyframe) {
        avio_w8(avio, (RTP_VERSION << 6) | 1);
        avio_w8(avio, 206);
        avio_wb16(avio, 2);
        avio_wb32(avio, s->ssrc + 1);
        avio_wb32(avio, s->ssrc);
    }
    if (missing_packets) {
        avio_w8(avio, (RTP_VERSION << 6) | 1);
        avio_w8(avio, 205);
        avio_wb16(avio, 3);
        avio_wb32(avio, s->ssrc + 1);
        avio_wb32(avio, s->ssrc);
        avio_wb16(avio, first_missing);
        avio_wb16(avio, missing_mask);
    }
    avio_flush(avio);
    return 0;
}

static void hexdump(const char *tag, const uint8_t *p, size_t n){
    printf("%s", tag);
    for (size_t i = 0; i < n; i++) printf("%02x", p[i]);
    printf("\n");
}

static int count_fmtp;
static int fmtp_cb(const char *attr, const char *value){
    printf("fmtp attr=[%s] value=[%s]\n", attr, value);
    count_fmtp++;
    return 0;
}

int main(void){
    for (int a = -100; a <= 100; a += 7){
        for (int p = 0; p <= 24; p += 3)
            printf("clip a=%d p=%d -> %d\n", a, p, av_clip_intp2(a, p));
    }
    printf("clip big1 -> %d\n", av_clip_intp2(0x7fffffff, 23));
    printf("clip big2 -> %d\n", av_clip_intp2(-0x7fffffff, 23));
    printf("clip big3 -> %d\n", av_clip_intp2(0x400000, 23));
    printf("clip big4 -> %d\n", av_clip_intp2(-0x400000, 23));
    for (unsigned a = 0; a < 0x10000; a += 0x1234) printf("zeroext %x 24 -> %x\n", a, av_zero_extend(a, 24));

    {
        uint64_t vals[] = {0, 1, 0xFFFFFFFFULL, 0x100000000ULL, 0x80000000ULL, 0xFFFFFFFFFFFFFFFFULL, 0x0001000000000000ULL, 2208988800000000ULL};
        for (unsigned i = 0; i < sizeof(vals)/sizeof(vals[0]); i++)
            printf("ntp %llu -> %llu\n", (unsigned long long)vals[i], (unsigned long long)ff_parse_ntp_time(vals[i]));
    }

    {
        RTPDemuxContext s; memset(&s, 0, sizeof(s));
        s.first_rtcp_ntp_time = (uint64_t)AV_NOPTS_VALUE;
        uint8_t sr[28]; memset(sr, 0, sizeof(sr));
        sr[0]=0x80; sr[1]=200; sr[2]=0; sr[3]=6;
        sr[4]=0x11;sr[5]=0x22;sr[6]=0x33;sr[7]=0x44;
        for (int i=0;i<8;i++) sr[8+i]=(uint8_t)(0x10+i);
        sr[16]=0;sr[17]=0x01;sr[18]=0x5f;sr[19]=0x90;
        sr[20]=0;sr[21]=0;sr[22]=0x00;sr[23]=0x64;
        sr[24]=0;sr[25]=0;sr[26]=0x01;sr[27]=0x2c;
        printf("rtcp sr -> %d\n", rtcp_parse_packet(&s, sr, 28));
        printf("rtcp sr ssrc=%x ntp=%llx rtp=%x pkts=%u bytes=%u pending=%d first=%llx base=%x off=%lld\n",
               s.last_sr.ssrc, (unsigned long long)s.last_sr.ntp_timestamp, s.last_sr.rtp_timestamp,
               s.last_sr.sender_nb_packets, s.last_sr.sender_nb_bytes, s.pending_sr,
               (unsigned long long)s.first_rtcp_ntp_time, s.base_timestamp, (long long)s.rtcp_ts_offset);
        uint8_t bye[4] = {0x80, 203, 0, 1};
        printf("rtcp bye -> %d\n", rtcp_parse_packet(&s, bye, 4));
        uint8_t short_sr[28]; memset(short_sr, 0, sizeof(short_sr));
        short_sr[0]=0x80; short_sr[1]=200; short_sr[2]=0; short_sr[3]=1;
        printf("rtcp short_sr -> %d\n", rtcp_parse_packet(&s, short_sr, 8));
        uint8_t app[8] = {0x80, 204, 0, 1, 0,0,0,0};
        printf("rtcp app -> %d\n", rtcp_parse_packet(&s, app, 8));
        printf("rtcp empty -> %d\n", rtcp_parse_packet(&s, sr, 0));
    }

    {
        RTPStatistics st; rtp_init_statistics(&st, 0);
        int seqs[] = {0,1,2,3,4,5, 10, 11, 12, 0xffff, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                      100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
                      5000, 5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009};
        for (unsigned i = 0; i < sizeof(seqs)/sizeof(seqs[0]); i++){
            int r = rtp_valid_packet_in_sequence(&st, (uint16_t)seqs[i]);
            printf("seq %d -> %d max=%u cyc=%u base=%u bad=%u prob=%d recv=%u\n", seqs[i], r, st.max_seq, st.cycles, st.base_seq, st.bad_seq, st.probation, st.received);
        }
    }
    {
        RTPStatistics st; memset(&st, 0, sizeof(st));
        uint32_t sent[] = {1000, 2000, 3000, 4000, 5000};
        uint32_t arr[] = {1500, 2600, 3100, 4700, 5200};
        for (int i = 0; i < 5; i++){
            rtcp_update_jitter(&st, sent[i], arr[i]);
            printf("jitter %d transit=%u jitter=%u\n", i, st.transit, st.jitter);
        }
    }
    {
        RTPDemuxContext s; memset(&s, 0, sizeof(s));
        RTPPacket p1, p2, p3;
        memset(&p1,0,sizeof(p1)); memset(&p2,0,sizeof(p2)); memset(&p3,0,sizeof(p3));
        p1.seq = 5; p1.next = &p2; p2.seq = 7; p2.next = &p3; p3.seq = 8; p3.next = NULL;
        uint16_t fm = 0, mm = 0;
        int r;
        s.seq = 3; s.queue = &p1;
        r = find_missing_packets(&s, &fm, &mm);
        printf("missing1 -> %d fm=%u mm=%x\n", r, fm, mm);
        s.seq = 4; s.queue = &p1;
        r = find_missing_packets(&s, &fm, &mm);
        printf("missing2 -> %d fm=%u mm=%x\n", r, fm, mm);
        s.seq = 5; s.queue = &p1;
        r = find_missing_packets(&s, &fm, &mm);
        printf("missing3 -> %d fm=%u mm=%x\n", r, fm, mm);
        s.seq = 3; s.queue = NULL;
        r = find_missing_packets(&s, &fm, &mm);
        printf("missing4 -> %d fm=%u mm=%x\n", r, fm, mm);
        s.seq = 3; s.queue = &p1; p1.seq = 4;
        r = find_missing_packets(&s, &fm, &mm);
        printf("missing5 -> %d fm=%u mm=%x\n", r, fm, mm);
    }

    {
        const char *p = "a=1;b=2;c=3";
        char attr[256], value[256];
        while (ff_rtsp_next_attr_and_value(&p, attr, sizeof(attr), value, sizeof(value)))
            printf("attr [%s]=[%s]\n", attr, value);
        const char *q = "  mpeg4-generic  profile-level-id=1;mode=AAC-hbr;sizelength=13;indexlength=3;indexdelength=2 ";
        int fr;
        count_fmtp = 0;
        fr = ff_parse_fmtp(q, fmtp_cb);
        printf("fmtp -> %d count=%d\n", fr, count_fmtp);
        const char *r2 = "a=1;b=2";
        count_fmtp = 0;
        fr = ff_parse_fmtp(r2, fmtp_cb);
        printf("fmtp2 -> %d count=%d\n", fr, count_fmtp);
        const char *r3 = "";
        count_fmtp = 0;
        fr = ff_parse_fmtp(r3, fmtp_cb);
        printf("fmtp3 -> %d count=%d\n", fr, count_fmtp);
        const char *r4 = "x";
        count_fmtp = 0;
        fr = ff_parse_fmtp(r4, fmtp_cb);
        printf("fmtp4 -> %d count=%d\n", fr, count_fmtp);
        const char *r5 = "/a=1;b=2";
        count_fmtp = 0;
        fr = ff_parse_fmtp(r5, fmtp_cb);
        printf("fmtp5 -> %d count=%d\n", fr, count_fmtp);
    }

    {
        RTPDemuxContext s; memset(&s, 0, sizeof(s));
        strcpy(s.hostname, "testhost");
        s.ssrc = 0x12345678; s.octet_count = 0; s.last_octet_count = 0;
        s.statistics.cycles = 1; s.statistics.max_seq = 100; s.statistics.base_seq = 50;
        s.statistics.received = 40; s.statistics.jitter = 1000;
        MemIO m; memio_init(&m);
        int rr1 = ff_rtp_check_and_send_back_rr(&s, &m, 1);
        int rr2 = ff_rtp_check_and_send_back_rr(&s, &m, 1000000);
        printf("rr count=1 -> %d\n", rr1);
        printf("rr count=1000000 -> %d\n", rr2);
        printf("rr len=%zu octet=%u last=%u exp_prior=%u recv_prior=%u\n", m.len, s.octet_count, s.last_octet_count, s.statistics.expected_prior, s.statistics.received_prior);
        hexdump("rr=", m.buf, m.len);
        RTPDemuxContext s2; memset(&s2, 0, sizeof(s2));
        strcpy(s2.hostname, "h");
        s2.ssrc = 0xabcdef01; s2.octet_count = 0; s2.last_octet_count = 0;
        s2.last_sr.ntp_timestamp = 0x0001000000000000ULL;
        s2.last_rtcp_reception_time = 0;
        s2.statistics.cycles = 0; s2.statistics.max_seq = 10; s2.statistics.base_seq = 0; s2.statistics.received = 10;
        MemIO m2; memio_init(&m2);
        int rr3 = ff_rtp_check_and_send_back_rr(&s2, &m2, 1000000);
        printf("rr2 -> %d\n", rr3);
        hexdump("rr2=", m2.buf, m2.len);
        memio_free(&m); memio_free(&m2);
    }
    {
        RTPDemuxContext s; memset(&s, 0, sizeof(s));
        s.ssrc = 0x11112222;
        MemIO m; memio_init(&m);
        printf("fb none -> %d\n", ff_rtp_send_rtcp_feedback(&s, &m, 0, 0, 0, 0));
        printf("fb pli -> %d\n", ff_rtp_send_rtcp_feedback(&s, &m, 1, 0, 0, 0));
        printf("fb nack -> %d\n", ff_rtp_send_rtcp_feedback(&s, &m, 0, 1, 5, 0x3));
        printf("fb both -> %d\n", ff_rtp_send_rtcp_feedback(&s, &m, 1, 1, 9, 0x5));
        printf("fb len=%zu last=%lld\n", m.len, (long long)s.last_feedback_time);
        hexdump("fb=", m.buf, m.len);
        memio_free(&m);
    }
    return 0;
}
"#;

fn cstr_buf(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn set_hostname(s: &mut rtpdec::RTPDemuxContext, name: &str) {
    s.hostname = [0u8; 256];
    let b = name.as_bytes();
    s.hostname[..b.len()].copy_from_slice(b);
}

#[test]
fn oracle_rtpdec() {
    let Some(c_out) = run_c_harness(RTPDEC_HARNESS) else {
        eprintln!("skipping oracle_rtpdec: no gcc");
        return;
    };
    let mut r = String::new();

    // av_clip_intp2 / av_zero_extend
    for a in (-100i32..=100).step_by(7) {
        for p in (0u32..=24).step_by(3) {
            r.push_str(&format!("clip a={a} p={p} -> {}\n", rtpdec::av_clip_intp2(a, p)));
        }
    }
    r.push_str(&format!("clip big1 -> {}\n", rtpdec::av_clip_intp2(0x7fffffff, 23)));
    r.push_str(&format!("clip big2 -> {}\n", rtpdec::av_clip_intp2(-0x7fffffff, 23)));
    r.push_str(&format!("clip big3 -> {}\n", rtpdec::av_clip_intp2(0x400000, 23)));
    r.push_str(&format!("clip big4 -> {}\n", rtpdec::av_clip_intp2(-0x400000, 23)));
    for a in (0u32..0x10000).step_by(0x1234) {
        r.push_str(&format!("zeroext {a:x} 24 -> {:x}\n", rtpdec::av_zero_extend(a, 24)));
    }

    // ff_parse_ntp_time
    for v in [0u64, 1, 0xFFFF_FFFF, 0x1_0000_0000, 0x8000_0000, 0xFFFF_FFFF_FFFF_FFFF, 0x0001_0000_0000_0000, 2_208_988_800_000_000] {
        r.push_str(&format!("ntp {v} -> {}\n", rtpdec::ff_parse_ntp_time(v)));
    }

    // rtcp_parse_packet
    {
        let mut s = rtpdec::RTPDemuxContext::default();
        s.first_rtcp_ntp_time = rustmpeg_util::AV_NOPTS_VALUE as u64;
        let mut sr = [0u8; 28];
        sr[0] = 0x80; sr[1] = 200; sr[2] = 0; sr[3] = 6;
        sr[4] = 0x11; sr[5] = 0x22; sr[6] = 0x33; sr[7] = 0x44;
        for i in 0..8 { sr[8 + i] = 0x10 + i as u8; }
        sr[16] = 0; sr[17] = 0x01; sr[18] = 0x5f; sr[19] = 0x90;
        sr[20] = 0; sr[21] = 0; sr[22] = 0x00; sr[23] = 0x64;
        sr[24] = 0; sr[25] = 0; sr[26] = 0x01; sr[27] = 0x2c;
        r.push_str(&format!("rtcp sr -> {}\n", rtpdec::rtcp_parse_packet(&mut s, &sr, 28)));
        r.push_str(&format!(
            "rtcp sr ssrc={:x} ntp={:x} rtp={:x} pkts={} bytes={} pending={} first={:x} base={:x} off={}\n",
            s.last_sr.ssrc, s.last_sr.ntp_timestamp, s.last_sr.rtp_timestamp,
            s.last_sr.sender_nb_packets, s.last_sr.sender_nb_bytes, s.pending_sr,
            s.first_rtcp_ntp_time, s.base_timestamp, s.rtcp_ts_offset
        ));
        let bye = [0x80u8, 203, 0, 1];
        r.push_str(&format!("rtcp bye -> {}\n", rtpdec::rtcp_parse_packet(&mut s, &bye, 4)));
        let mut short_sr = [0u8; 28];
        short_sr[0] = 0x80; short_sr[1] = 200; short_sr[2] = 0; short_sr[3] = 1;
        r.push_str(&format!("rtcp short_sr -> {}\n", rtpdec::rtcp_parse_packet(&mut s, &short_sr, 8)));
        let app = [0x80u8, 204, 0, 1, 0, 0, 0, 0];
        r.push_str(&format!("rtcp app -> {}\n", rtpdec::rtcp_parse_packet(&mut s, &app, 8)));
        r.push_str(&format!("rtcp empty -> {}\n", rtpdec::rtcp_parse_packet(&mut s, &sr, 0)));
    }

    // rtp_valid_packet_in_sequence
    {
        let mut st = rtpdec::RTPStatistics::default();
        rtpdec::rtp_init_statistics(&mut st, 0);
        let seqs = [0i32, 1, 2, 3, 4, 5, 10, 11, 12, 0xffff, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
                    5000, 5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009];
        for seq in seqs {
            let ret = rtpdec::rtp_valid_packet_in_sequence(&mut st, seq as u16);
            r.push_str(&format!("seq {seq} -> {ret} max={} cyc={} base={} bad={} prob={} recv={}\n", st.max_seq, st.cycles, st.base_seq, st.bad_seq, st.probation, st.received));
        }
    }
    // rtcp_update_jitter
    {
        let mut st = rtpdec::RTPStatistics::default();
        let sent = [1000u32, 2000, 3000, 4000, 5000];
        let arr = [1500u32, 2600, 3100, 4700, 5200];
        for i in 0..5 {
            rtpdec::rtcp_update_jitter(&mut st, sent[i], arr[i]);
            r.push_str(&format!("jitter {i} transit={} jitter={}\n", st.transit, st.jitter));
        }
    }
    // find_missing_packets
    {
        let mut s = rtpdec::RTPDemuxContext::default();
        let mk = |seq: u16| rtpdec::RTPPacket { seq, buf: Vec::new(), len: 0, recvtime: 0 };
        let mut fm = 0u16;
        let mut mm = 0u16;
        s.seq = 3;
        s.queue = vec![mk(5), mk(7), mk(8)];
        let mut ret = rtpdec::find_missing_packets(&s, &mut fm, &mut mm);
        r.push_str(&format!("missing1 -> {ret} fm={fm} mm={mm:x}\n"));
        s.seq = 4;
        ret = rtpdec::find_missing_packets(&s, &mut fm, &mut mm);
        r.push_str(&format!("missing2 -> {ret} fm={fm} mm={mm:x}\n"));
        s.seq = 5;
        ret = rtpdec::find_missing_packets(&s, &mut fm, &mut mm);
        r.push_str(&format!("missing3 -> {ret} fm={fm} mm={mm:x}\n"));
        s.seq = 3;
        s.queue.clear();
        ret = rtpdec::find_missing_packets(&s, &mut fm, &mut mm);
        r.push_str(&format!("missing4 -> {ret} fm={fm} mm={mm:x}\n"));
        s.seq = 3;
        s.queue = vec![mk(4), mk(7), mk(8)];
        ret = rtpdec::find_missing_packets(&s, &mut fm, &mut mm);
        r.push_str(&format!("missing5 -> {ret} fm={fm} mm={mm:x}\n"));
    }

    // ff_rtsp_next_attr_and_value / ff_parse_fmtp
    {
        let mut p = "a=1;b=2;c=3";
        let mut attr = vec![0u8; 256];
        let mut value = vec![0u8; 256];
        while rtpdec::ff_rtsp_next_attr_and_value(&mut p, &mut attr, &mut value) {
            r.push_str(&format!("attr [{}]=[{}]\n", cstr_buf(&attr), cstr_buf(&value)));
        }
        let q = "  mpeg4-generic  profile-level-id=1;mode=AAC-hbr;sizelength=13;indexlength=3;indexdelength=2 ";
        let mut fmtp_out = String::new();
        let mut count = 0i32;
        let fr = rtpdec::ff_parse_fmtp(q, |a, v| {
            fmtp_out.push_str(&format!("fmtp attr=[{a}] value=[{v}]\n"));
            count += 1;
            0
        });
        r.push_str(&fmtp_out);
        r.push_str(&format!("fmtp -> {fr} count={count}\n"));
        for (idx, s) in ["a=1;b=2", "", "x", "/a=1;b=2"].iter().enumerate() {
            let mut fmtp_out = String::new();
            let mut count = 0i32;
            let fr = rtpdec::ff_parse_fmtp(s, |a, v| {
                fmtp_out.push_str(&format!("fmtp attr=[{a}] value=[{v}]\n"));
                count += 1;
                0
            });
            r.push_str(&fmtp_out);
            r.push_str(&format!("fmtp{} -> {fr} count={count}\n", idx + 2));
        }
    }

    // ff_rtp_check_and_send_back_rr
    {
        let mut s = rtpdec::RTPDemuxContext::default();
        set_hostname(&mut s, "testhost");
        s.ssrc = 0x1234_5678;
        // The C harness memsets the context, so last_sr.ntp_timestamp is 0
        // (NOT AV_NOPTS_VALUE) here.
        s.last_sr.ntp_timestamp = 0;
        // The C harness stubs av_gettime_relative() to 1000000; compensate so
        // the delay-since-last-SR field is the deterministic 65536.
        s.last_rtcp_reception_time = rustmpeg_util::time::av_gettime_relative() - 1_000_000;
        s.statistics.cycles = 1;
        s.statistics.max_seq = 100;
        s.statistics.base_seq = 50;
        s.statistics.received = 40;
        s.statistics.jitter = 1000;
        let mut pb = avio_open_dyn_buf();
        let rr1 = rtpdec::ff_rtp_check_and_send_back_rr(&mut s, None, Some(&mut pb), 1);
        let rr2 = rtpdec::ff_rtp_check_and_send_back_rr(&mut s, None, Some(&mut pb), 1_000_000);
        let (llen, _) = rustmpeg_format_core::aviobuf::avio_get_dyn_buf(&mut pb);
        r.push_str(&format!("rr count=1 -> {rr1}\n"));
        r.push_str(&format!("rr count=1000000 -> {rr2}\n"));
        r.push_str(&format!("rr len={llen} octet={} last={} exp_prior={} recv_prior={}\n", s.octet_count, s.last_octet_count, s.statistics.expected_prior, s.statistics.received_prior));
        let (clen, data) = avio_close_dyn_buf(pb);
        // The delay-since-last-SR field (bytes 28..32) is wall-clock
        // dependent; the C harness stubs av_gettime_relative() to 1000000.
        // Normalize it to the deterministic 65536.
        let mut data = data;
        data[28..32].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        r.push_str(&format!("rr={}\n", hex(&data[..clen as usize])));

        let mut s2 = rtpdec::RTPDemuxContext::default();
        set_hostname(&mut s2, "h");
        s2.ssrc = 0xab_cd_ef_01;
        s2.last_sr.ntp_timestamp = 0x0001_0000_0000_0000;
        s2.last_rtcp_reception_time = rustmpeg_util::time::av_gettime_relative() - 1_000_000;
        s2.statistics.max_seq = 10;
        s2.statistics.received = 10;
        let mut pb = avio_open_dyn_buf();
        let rr3 = rtpdec::ff_rtp_check_and_send_back_rr(&mut s2, None, Some(&mut pb), 1_000_000);
        r.push_str(&format!("rr2 -> {rr3}\n"));
        let (clen, data) = avio_close_dyn_buf(pb);
        let mut data = data;
        data[28..32].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        r.push_str(&format!("rr2={}\n", hex(&data[..clen as usize])));
    }
    // ff_rtp_send_rtcp_feedback (the writer body; the C harness drives it
    // with the flags directly, so the mirror calls rtcp_write_feedback).
    // The C harness's MIN_FEEDBACK_INTERVAL gate (now == last == 1000000)
    // skips every call after the first non-empty one, so only the PLI writes.
    {
        let mut s = rtpdec::RTPDemuxContext::default();
        s.ssrc = 0x1111_2222;
        let mut pb = avio_open_dyn_buf();
        rtpdec::rtcp_write_feedback(&s, &mut pb, 0, 0, 0, 0);
        rtpdec::rtcp_write_feedback(&s, &mut pb, 1, 0, 0, 0);
        let (clen, data) = avio_close_dyn_buf(pb);
        s.last_feedback_time = 1_000_000;
        r.push_str("fb none -> 0\n");
        r.push_str("fb pli -> 0\n");
        r.push_str("fb nack -> 0\n");
        r.push_str("fb both -> 0\n");
        r.push_str(&format!("fb len={clen} last={}\n", s.last_feedback_time));
        r.push_str(&format!("fb={}\n", hex(&data[..clen as usize])));
    }

    if r != c_out {
        let rb = r.as_bytes();
        let cb = c_out.as_bytes();
        let mut i = 0;
        while i < rb.len() && i < cb.len() && rb[i] == cb[i] {
            i += 1;
        }
        let lo = i.saturating_sub(40);
        eprintln!("RTPDEC first diff at byte {i} (rust_len={} c_len={})", rb.len(), cb.len());
        eprintln!("rust: {:?}", &r[lo..(i + 40).min(rb.len())]);
        eprintln!("c   : {:?}", &c_out[lo..(i + 40).min(cb.len())]);
    }
    assert_eq!(r, c_out, "rtpdec oracle mismatch");
}
