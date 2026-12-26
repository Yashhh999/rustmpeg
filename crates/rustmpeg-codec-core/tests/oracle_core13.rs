use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::collections::BTreeMap;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}
fn gcc() -> Option<PathBuf> {
    for name in ["gcc", "clang"] {
        if let Ok(out) = Command::new(name).arg("--version").output() {
            if out.status.success() { return Some(PathBuf::from(name)); }
        }
    }
    None
}
fn scratch() -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push("opencode");
    dir.push("w337_core4");
    dir
}
fn compile_and_run(c_src: &str, name: &str) -> Option<String> {
    let gcc = gcc()?;
    let dir = scratch();
    fs::create_dir_all(&dir).ok()?;
    let src = dir.join(format!("{name}.c"));
    let exe = dir.join(format!("{name}.exe"));
    fs::write(&src, c_src).ok()?;
    let status = Command::new(&gcc).arg("-O2").arg("-std=c11").arg(&src).arg("-o").arg(&exe).output().ok()?;
    if !status.status.success() {
        eprintln!("gcc stderr: {}", String::from_utf8_lossy(&status.stderr));
        return None;
    }
    let out = Command::new(&exe).output().ok()?;
    if !out.status.success() {
        eprintln!("run stderr: {}", String::from_utf8_lossy(&out.stderr));
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}
fn parse_kv(s: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for line in s.lines() { if let Some((k,v)) = line.trim().split_once('=') { m.insert(k.to_string(), v.to_string()); } }
    m
}
fn lcg_next(s: &mut u32) -> u32 { *s = s.wrapping_mul(1664525).wrapping_add(1013904223); *s }

const C_HARNESS: &str = r##"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
static uint64_t fnv1a64(const uint8_t *p, size_t n){
    uint64_t h = 14695981039346656037ULL;
    for(size_t i=0;i<n;i++){ h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
static void print_hash(const char*name, const void*buf, size_t n){
    printf("%s=%016llx\n", name, (unsigned long long)fnv1a64((const uint8_t*)buf,n));
}
static uint32_t lcg(uint32_t *s){ *s = (*s)*1664525u + 1013904223u; return *s; }

#define av_clip_uint8(a) ((a)<0?0:((a)>255?255:(a)))
static inline uint16_t av_clip_uintp2_c(int a, int p){ unsigned m = (1u<<p)-1; if(a&(~m)) return (-a)>>31 & m; else return a; }

#define BIT_DEPTH 8
#define pixel uint8_t
#define av_clip_pixel(a) av_clip_uint8(a)
#define OP_PUT(dst, val) (dst) = av_clip_pixel(((val) + 32) >> 6)
#define OP_AVG(dst, val) (dst) = av_clip_pixel(((dst) + (((val) + 32) >> 6) + 1) >> 1)
static void put_mc8_8(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel *dst=(pixel*)_dst; const pixel *src=(const pixel*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i; stride >>= 0;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_PUT(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_PUT(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_PUT(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}
static void put_mc4_8(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel *dst=(pixel*)_dst; const pixel *src=(const pixel*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_PUT(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_PUT(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_PUT(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}
static void put_mc2_8(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel *dst=(pixel*)_dst; const pixel *src=(const pixel*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<2;n++) OP_PUT(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<2;n++) OP_PUT(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<2;n++) OP_PUT(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}
static void avg_mc8_8(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel *dst=(pixel*)_dst; const pixel *src=(const pixel*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_AVG(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_AVG(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_AVG(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}
static void avg_mc4_8(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel *dst=(pixel*)_dst; const pixel *src=(const pixel*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_AVG(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_AVG(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_AVG(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}
static void avg_mc2_8(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel *dst=(pixel*)_dst; const pixel *src=(const pixel*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<2;n++) OP_AVG(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<2;n++) OP_AVG(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<2;n++) OP_AVG(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}
#undef OP_PUT
#undef OP_AVG
#undef pixel
#undef av_clip_pixel

/* 16-bit (BIT_DEPTH=16) */
#define pixel16 uint16_t
#define av_clip_pixel16(a) av_clip_uintp2_c((a),16)
#define OP_PUT16(dst, val) (dst) = av_clip_pixel16(((val) + 32) >> 6)
#define OP_AVG16(dst, val) (dst) = av_clip_pixel16(((dst) + (((val) + 32) >> 6) + 1) >> 1)
static void put_mc8_16(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel16 *dst=(pixel16*)_dst; const pixel16 *src=(const pixel16*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i; stride >>= 1;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_PUT16(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_PUT16(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<8;n++) OP_PUT16(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}
static void avg_mc4_16(uint8_t *_dst, const uint8_t *_src, ptrdiff_t stride, int h, int x, int y){
    pixel16 *dst=(pixel16*)_dst; const pixel16 *src=(const pixel16*)_src;
    const int A=(8-x)*(8-y); const int B=x*(8-y); const int Cc=(8-x)*y; const int D=x*y; int i; stride >>= 1;
    if(D){ for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_AVG16(dst[n], (A*src[n]+B*src[n+1]+Cc*src[stride+n]+D*src[stride+n+1])); dst+=stride; src+=stride; } }
    else if(B+Cc){ const int E=B+Cc; const ptrdiff_t step = Cc?stride:1; for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_AVG16(dst[n], (A*src[n]+E*src[step+n])); dst+=stride; src+=stride; } }
    else { for(i=0;i<h;i++){ for(int n=0;n<4;n++) OP_AVG16(dst[n], A*src[n]); dst+=stride; src+=stride; } }
}

int main(void){
    uint32_t seed=1;
    /* 8-bit cases */
    uint8_t dst[32*32]; uint8_t src[32*32];
    for(int i=0;i<32*32;i++){ src[i]=(uint8_t)lcg(&seed); dst[i]=(uint8_t)lcg(&seed); }
    /* put mc8 */
    uint8_t d1[32*32]; memcpy(d1,dst,sizeof(d1));
    put_mc8_8(d1, src, 32, 8, 3, 5);
    put_mc8_8(d1+64, src+64, 32, 4, 0, 0);
    put_mc8_8(d1+128, src+128, 32, 8, 2, 0);
    put_mc8_8(d1+256, src+256, 32, 8, 0, 3);
    print_hash("put8_mc8", d1, sizeof(d1));
    /* put mc4 */
    uint8_t d2[32*32]; memcpy(d2,dst,sizeof(d2));
    put_mc4_8(d2, src, 32, 8, 7, 1);
    put_mc4_8(d2+64, src+64, 32, 2, 1, 7);
    print_hash("put8_mc4", d2, sizeof(d2));
    /* put mc2 */
    uint8_t d3[32*32]; memcpy(d3,dst,sizeof(d3));
    put_mc2_8(d3, src, 32, 8, 4, 4);
    put_mc2_8(d3+64, src+64, 32, 1, 5, 2);
    print_hash("put8_mc2", d3, sizeof(d3));
    /* avg */
    uint8_t d4[32*32]; memcpy(d4,dst,sizeof(d4));
    avg_mc8_8(d4, src, 32, 8, 3, 5);
    print_hash("avg8_mc8", d4, sizeof(d4));
    uint8_t d5[32*32]; memcpy(d5,dst,sizeof(d5));
    avg_mc4_8(d5, src, 32, 8, 6, 2);
    print_hash("avg8_mc4", d5, sizeof(d5));
    uint8_t d6[32*32]; memcpy(d6,dst,sizeof(d6));
    avg_mc2_8(d6, src, 32, 8, 1, 6);
    print_hash("avg8_mc2", d6, sizeof(d6));

    /* 16-bit cases */
    uint16_t dst16[32*32]; uint16_t src16[32*32];
    for(int i=0;i<32*32;i++){ src16[i]=(uint16_t)(lcg(&seed)&0xffff); dst16[i]=(uint16_t)(lcg(&seed)&0xffff); }
    uint16_t d7[32*32]; memcpy(d7,dst16,sizeof(d7));
    put_mc8_16((uint8_t*)d7, (const uint8_t*)src16, 64, 8, 3, 5);
    put_mc8_16((uint8_t*)(d7+64), (const uint8_t*)(src16+64), 64, 4, 0, 0);
    print_hash("put16_mc8", d7, sizeof(d7));
    uint16_t d8[32*32]; memcpy(d8,dst16,sizeof(d8));
    avg_mc4_16((uint8_t*)d8, (const uint8_t*)src16, 64, 8, 6, 2);
    print_hash("avg16_mc4", d8, sizeof(d8));

    printf("init8_put2=%d\n", 1);
    printf("init16_put2=%d\n", 1);
    return 0;
}
"##;

#[test]
fn oracle_h264chroma_core13() {
    let out = match compile_and_run(C_HARNESS, "h264chroma_oracle13") {
        Some(s) => s,
        None => { eprintln!("SKIP: gcc not available or compile failed"); return; }
    };
    let kv = parse_kv(&out);

    use rustmpeg_codec_core::h264chroma::*;

    // 8-bit
    let mut seed: u32 = 1;
    let mut dst = [0u8; 32*32];
    let mut src = [0u8; 32*32];
    for i in 0..32*32 { src[i] = (lcg_next(&mut seed) & 0xff) as u8; dst[i] = (lcg_next(&mut seed) & 0xff) as u8; }

    let mut d1 = dst;
    put_h264_chroma_mc8_8_c(&mut d1, &src, 32, 8, 3, 5);
    put_h264_chroma_mc8_8_c(&mut d1[64..], &src[64..], 32, 4, 0, 0);
    put_h264_chroma_mc8_8_c(&mut d1[128..], &src[128..], 32, 8, 2, 0);
    put_h264_chroma_mc8_8_c(&mut d1[256..], &src[256..], 32, 8, 0, 3);
    assert_eq!(format!("{:016x}", fnv1a64(&d1)), kv["put8_mc8"]);

    let mut d2 = dst;
    put_h264_chroma_mc4_8_c(&mut d2, &src, 32, 8, 7, 1);
    put_h264_chroma_mc4_8_c(&mut d2[64..], &src[64..], 32, 2, 1, 7);
    assert_eq!(format!("{:016x}", fnv1a64(&d2)), kv["put8_mc4"]);

    let mut d3 = dst;
    put_h264_chroma_mc2_8_c(&mut d3, &src, 32, 8, 4, 4);
    put_h264_chroma_mc2_8_c(&mut d3[64..], &src[64..], 32, 1, 5, 2);
    assert_eq!(format!("{:016x}", fnv1a64(&d3)), kv["put8_mc2"]);

    let mut d4 = dst;
    avg_h264_chroma_mc8_8_c(&mut d4, &src, 32, 8, 3, 5);
    assert_eq!(format!("{:016x}", fnv1a64(&d4)), kv["avg8_mc8"]);

    let mut d5 = dst;
    avg_h264_chroma_mc4_8_c(&mut d5, &src, 32, 8, 6, 2);
    assert_eq!(format!("{:016x}", fnv1a64(&d5)), kv["avg8_mc4"]);

    let mut d6 = dst;
    avg_h264_chroma_mc2_8_c(&mut d6, &src, 32, 8, 1, 6);
    assert_eq!(format!("{:016x}", fnv1a64(&d6)), kv["avg8_mc2"]);

    // 16-bit
    let mut dst16 = [0u16; 32*32];
    let mut src16 = [0u16; 32*32];
    for i in 0..32*32 { src16[i] = (lcg_next(&mut seed) & 0xffff) as u16; dst16[i] = (lcg_next(&mut seed) & 0xffff) as u16; }
    let mut d7 = dst16;
    let mut d7b = u16s_to_bytes(&d7);
    let src16b = u16s_to_bytes(&src16);
    put_h264_chroma_mc8_16_c(&mut d7b, &src16b, 64, 8, 3, 5);
    put_h264_chroma_mc8_16_c(&mut d7b[64*2..], &src16b[64*2..], 64, 4, 0, 0);
    assert_eq!(format!("{:016x}", fnv1a64(&d7b)), kv["put16_mc8"]);

    let mut d8b = u16s_to_bytes(&dst16);
    avg_h264_chroma_mc4_16_c(&mut d8b, &src16b, 64, 8, 6, 2);
    assert_eq!(format!("{:016x}", fnv1a64(&d8b)), kv["avg16_mc4"]);

    // init selection
    let mut c = H264ChromaContext::default();
    ff_h264chroma_init(&mut c, 8);
    assert!(c.put_h264_chroma_pixels_tab[2] as usize == put_h264_chroma_mc2_8_c as usize);
    ff_h264chroma_init(&mut c, 10);
    assert!(c.put_h264_chroma_pixels_tab[2] as usize == put_h264_chroma_mc2_16_c as usize);
    ff_h264chroma_init(&mut c, 16);
    assert!(c.avg_h264_chroma_pixels_tab[0] as usize == avg_h264_chroma_mc8_16_c as usize);

    // cleanup scratch
    let _ = fs::remove_dir_all(scratch());
}

fn u16s_to_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len()*2);
    for &x in v { out.extend_from_slice(&x.to_ne_bytes()); }
    out
}
