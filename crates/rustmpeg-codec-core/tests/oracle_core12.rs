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
fn compile_and_run(c_src: &str, name: &str) -> Option<String> {
    let gcc = gcc()?;
    let mut dir = std::env::temp_dir();
    dir.push("opencode");
    dir.push("w337_core3");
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
fn blk_to_bytes(blk: &[i16;64], out: &mut [u8]) {
    for (i, &v) in blk.iter().enumerate() { let b = v.to_ne_bytes(); out[i*2]=b[0]; out[i*2+1]=b[1]; }
}
const C_HARNESS: &str = r##"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint64_t fnv1a64(const uint8_t *p, size_t n){
    uint64_t h = 14695981039346656037ULL;
    for(size_t i=0;i<n;i++){ h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
static void print_hash(const char*name, const void*buf, size_t n){
    printf("%s=%016llx\n", name, (unsigned long long)fnv1a64((const uint8_t*)buf,n));
}
static uint32_t lcg(uint32_t *s){ *s = (*s)*1664525u + 1013904223u; return *s; }
static inline uint8_t av_clip_uint8_c(int a){ if (a&(~0xFF)) return (-a)>>31; else return a; }

#define SUINT int
#define MUL(a,b) ((int)((SUINT)(a) * (b)))
#define MAC(a,b,c) ((a) += (SUINT)(b) * (c))

static inline void idctRowCondDC(int16_t *row, int extra_shift, int W1,int W2,int W3,int W4,int W5,int W6,int W7,int ROW_SHIFT,int DC_SHIFT, int has_dc_shortcut){
    int a0,a1,a2,a3,b0,b1,b2,b3;
    if (has_dc_shortcut && !(row[1]|row[2]|row[3]|row[4]|row[5]|row[6]|row[7])) {
        uint16_t temp;
        if (DC_SHIFT - extra_shift >= 0) temp = (row[0] * (1 << (DC_SHIFT - extra_shift))) & 0xffff;
        else temp = ((row[0] + (1<<(extra_shift - DC_SHIFT-1))) >> (extra_shift - DC_SHIFT)) & 0xffff;
        for(int i=0;i<8;i++) row[i]= (int16_t)temp;
        return;
    }
    a0 = ((SUINT)W4 * row[0]) + (1 << (ROW_SHIFT + extra_shift - 1));
    a1 = a0; a2 = a0; a3 = a0;
    a0 += (SUINT)W2 * row[2]; a1 += (SUINT)W6 * row[2]; a2 -= (SUINT)W6 * row[2]; a3 -= (SUINT)W2 * row[2];
    b0 = MUL(W1, row[1]); MAC(b0, W3, row[3]);
    b1 = MUL(W3, row[1]); MAC(b1, -W7, row[3]);
    b2 = MUL(W5, row[1]); MAC(b2, -W1, row[3]);
    b3 = MUL(W7, row[1]); MAC(b3, -W5, row[3]);
    if (row[4] || row[5] || row[6] || row[7]) {
        a0 += (SUINT)  W4*row[4] + (SUINT)W6*row[6];
        a1 += (SUINT)- W4*row[4] - (SUINT)W2*row[6];
        a2 += (SUINT)- W4*row[4] + (SUINT)W2*row[6];
        a3 += (SUINT)  W4*row[4] - (SUINT)W6*row[6];
        MAC(b0,  W5, row[5]); MAC(b0,  W7, row[7]);
        MAC(b1, -W1, row[5]); MAC(b1, -W5, row[7]);
        MAC(b2,  W7, row[5]); MAC(b2,  W3, row[7]);
        MAC(b3,  W3, row[5]); MAC(b3, -W1, row[7]);
    }
    row[0] = (int)(a0 + b0) >> (ROW_SHIFT + extra_shift);
    row[7] = (int)(a0 - b0) >> (ROW_SHIFT + extra_shift);
    row[1] = (int)(a1 + b1) >> (ROW_SHIFT + extra_shift);
    row[6] = (int)(a1 - b1) >> (ROW_SHIFT + extra_shift);
    row[2] = (int)(a2 + b2) >> (ROW_SHIFT + extra_shift);
    row[5] = (int)(a2 - b2) >> (ROW_SHIFT + extra_shift);
    row[3] = (int)(a3 + b3) >> (ROW_SHIFT + extra_shift);
    row[4] = (int)(a3 - b3) >> (ROW_SHIFT + extra_shift);
}

static inline void idctSparseCol(int16_t *col, int W1,int W2,int W3,int W4,int W5,int W6,int W7,int COL_SHIFT){
    int a0,a1,a2,a3,b0,b1,b2,b3;
    a0 = (SUINT)W4 * (col[8*0] + ((1<<(COL_SHIFT-1))/W4));
    a1=a0; a2=a0; a3=a0;
    a0 += (SUINT) W2*col[8*2]; a1 += (SUINT) W6*col[8*2]; a2 += (SUINT)-W6*col[8*2]; a3 += (SUINT)-W2*col[8*2];
    b0 = MUL(W1, col[8*1]); b1 = MUL(W3, col[8*1]); b2 = MUL(W5, col[8*1]); b3 = MUL(W7, col[8*1]);
    MAC(b0,  W3, col[8*3]); MAC(b1, -W7, col[8*3]); MAC(b2, -W1, col[8*3]); MAC(b3, -W5, col[8*3]);
    if (col[8*4]) { a0 += (SUINT) W4*col[8*4]; a1 += (SUINT)-W4*col[8*4]; a2 += (SUINT)-W4*col[8*4]; a3 += (SUINT) W4*col[8*4]; }
    if (col[8*5]) { MAC(b0,  W5, col[8*5]); MAC(b1, -W1, col[8*5]); MAC(b2,  W7, col[8*5]); MAC(b3,  W3, col[8*5]); }
    if (col[8*6]) { a0 += (SUINT) W6*col[8*6]; a1 += (SUINT)-W2*col[8*6]; a2 += (SUINT) W2*col[8*6]; a3 += (SUINT)-W6*col[8*6]; }
    if (col[8*7]) { MAC(b0,  W7, col[8*7]); MAC(b1, -W5, col[8*7]); MAC(b2,  W3, col[8*7]); MAC(b3, -W1, col[8*7]); }
    col[0 ] = ((int)(a0 + b0) >> COL_SHIFT);
    col[8 ] = ((int)(a1 + b1) >> COL_SHIFT);
    col[16] = ((int)(a2 + b2) >> COL_SHIFT);
    col[24] = ((int)(a3 + b3) >> COL_SHIFT);
    col[32] = ((int)(a3 - b3) >> COL_SHIFT);
    col[40] = ((int)(a2 - b2) >> COL_SHIFT);
    col[48] = ((int)(a1 - b1) >> COL_SHIFT);
    col[56] = ((int)(a0 - b0) >> COL_SHIFT);
}
static inline void idctSparseColPut(uint8_t *dest, int line_size, int16_t *col, int W1,int W2,int W3,int W4,int W5,int W6,int W7,int COL_SHIFT){
    int a0,a1,a2,a3,b0,b1,b2,b3;
    a0 = (SUINT)W4 * (col[8*0] + ((1<<(COL_SHIFT-1))/W4)); a1=a0;a2=a0;a3=a0;
    a0 += (SUINT) W2*col[8*2]; a1 += (SUINT) W6*col[8*2]; a2 += (SUINT)-W6*col[8*2]; a3 += (SUINT)-W2*col[8*2];
    b0 = MUL(W1, col[8*1]); b1 = MUL(W3, col[8*1]); b2 = MUL(W5, col[8*1]); b3 = MUL(W7, col[8*1]);
    MAC(b0,  W3, col[8*3]); MAC(b1, -W7, col[8*3]); MAC(b2, -W1, col[8*3]); MAC(b3, -W5, col[8*3]);
    if (col[8*4]) { a0 += (SUINT) W4*col[8*4]; a1 += (SUINT)-W4*col[8*4]; a2 += (SUINT)-W4*col[8*4]; a3 += (SUINT) W4*col[8*4]; }
    if (col[8*5]) { MAC(b0,  W5, col[8*5]); MAC(b1, -W1, col[8*5]); MAC(b2,  W7, col[8*5]); MAC(b3,  W3, col[8*5]); }
    if (col[8*6]) { a0 += (SUINT) W6*col[8*6]; a1 += (SUINT)-W2*col[8*6]; a2 += (SUINT) W2*col[8*6]; a3 += (SUINT)-W6*col[8*6]; }
    if (col[8*7]) { MAC(b0,  W7, col[8*7]); MAC(b1, -W5, col[8*7]); MAC(b2,  W3, col[8*7]); MAC(b3, -W1, col[8*7]); }
    dest[0]=av_clip_uint8_c((int)(a0+b0)>>COL_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((int)(a1+b1)>>COL_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((int)(a2+b2)>>COL_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((int)(a3+b3)>>COL_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((int)(a3-b3)>>COL_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((int)(a2-b2)>>COL_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((int)(a1-b1)>>COL_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((int)(a0-b0)>>COL_SHIFT);
}
static inline void idctSparseColAdd(uint8_t *dest, int line_size, int16_t *col, int W1,int W2,int W3,int W4,int W5,int W6,int W7,int COL_SHIFT){
    int a0,a1,a2,a3,b0,b1,b2,b3;
    a0 = (SUINT)W4 * (col[8*0] + ((1<<(COL_SHIFT-1))/W4)); a1=a0;a2=a0;a3=a0;
    a0 += (SUINT) W2*col[8*2]; a1 += (SUINT) W6*col[8*2]; a2 += (SUINT)-W6*col[8*2]; a3 += (SUINT)-W2*col[8*2];
    b0 = MUL(W1, col[8*1]); b1 = MUL(W3, col[8*1]); b2 = MUL(W5, col[8*1]); b3 = MUL(W7, col[8*1]);
    MAC(b0,  W3, col[8*3]); MAC(b1, -W7, col[8*3]); MAC(b2, -W1, col[8*3]); MAC(b3, -W5, col[8*3]);
    if (col[8*4]) { a0 += (SUINT) W4*col[8*4]; a1 += (SUINT)-W4*col[8*4]; a2 += (SUINT)-W4*col[8*4]; a3 += (SUINT) W4*col[8*4]; }
    if (col[8*5]) { MAC(b0,  W5, col[8*5]); MAC(b1, -W1, col[8*5]); MAC(b2,  W7, col[8*5]); MAC(b3,  W3, col[8*5]); }
    if (col[8*6]) { a0 += (SUINT) W6*col[8*6]; a1 += (SUINT)-W2*col[8*6]; a2 += (SUINT) W2*col[8*6]; a3 += (SUINT)-W6*col[8*6]; }
    if (col[8*7]) { MAC(b0,  W7, col[8*7]); MAC(b1, -W5, col[8*7]); MAC(b2,  W3, col[8*7]); MAC(b3, -W1, col[8*7]); }
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a0+b0)>>COL_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a1+b1)>>COL_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a2+b2)>>COL_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a3+b3)>>COL_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a3-b3)>>COL_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a2-b2)>>COL_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a1-b1)>>COL_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((int)(a0-b0)>>COL_SHIFT));
}

static void do_idct(int16_t *block, int W1,int W2,int W3,int W4,int W5,int W6,int W7,int ROW_SHIFT,int COL_SHIFT,int DC_SHIFT,int has_dc){
    for(int i=0;i<8;i++) idctRowCondDC(block+i*8,0,W1,W2,W3,W4,W5,W6,W7,ROW_SHIFT,DC_SHIFT,has_dc);
    for(int i=0;i<8;i++) idctSparseCol(block+i,W1,W2,W3,W4,W5,W6,W7,COL_SHIFT);
}
static void do_put(uint8_t *dest,int line_size,int16_t *block, int W1,int W2,int W3,int W4,int W5,int W6,int W7,int ROW_SHIFT,int COL_SHIFT,int DC_SHIFT,int has_dc){
    for(int i=0;i<8;i++) idctRowCondDC(block+i*8,0,W1,W2,W3,W4,W5,W6,W7,ROW_SHIFT,DC_SHIFT,has_dc);
    for(int i=0;i<8;i++) idctSparseColPut(dest+i,line_size,block+i,W1,W2,W3,W4,W5,W6,W7,COL_SHIFT);
}
static void do_add(uint8_t *dest,int line_size,int16_t *block, int W1,int W2,int W3,int W4,int W5,int W6,int W7,int ROW_SHIFT,int COL_SHIFT,int DC_SHIFT,int has_dc){
    for(int i=0;i<8;i++) idctRowCondDC(block+i*8,0,W1,W2,W3,W4,W5,W6,W7,ROW_SHIFT,DC_SHIFT,has_dc);
    for(int i=0;i<8;i++) idctSparseColAdd(dest+i,line_size,block+i,W1,W2,W3,W4,W5,W6,W7,COL_SHIFT);
}

/* 4-pt helpers for 248/84/48/44 */
static inline void idct4col_put_248(uint8_t *dest, int line_size, const int16_t *col){
    const int C1=2676,C2=1108,C_SHIFT=17,CN_SHIFT=12; int a0=col[0],a1=col[16],a2=col[32],a3=col[48];
    int c0=((a0+a2)*(1<<(CN_SHIFT-1)))+(1<<(C_SHIFT-1)); int c2=((a0-a2)*(1<<(CN_SHIFT-1)))+(1<<(C_SHIFT-1));
    int c1=a1*C1+a3*C2; int c3=a1*C2-a3*C1;
    dest[0]=av_clip_uint8_c((c0+c1)>>C_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((c2+c3)>>C_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((c2-c3)>>C_SHIFT); dest+=line_size;
    dest[0]=av_clip_uint8_c((c0-c1)>>C_SHIFT);
}
static inline void idct4col_add_wmv(uint8_t *dest, int line_size, const int16_t *col){
    const int C1=3784,C2=1567,C3=2896,C_SHIFT=17; int a0=col[0],a1=col[8],a2=col[16],a3=col[24];
    int c0=(a0+a2)*C3+(1<<(C_SHIFT-1)); int c2=(a0-a2)*C3+(1<<(C_SHIFT-1));
    int c1=a1*C1+a3*C2; int c3=a1*C2-a3*C1;
    dest[0]=av_clip_uint8_c(dest[0]+((c0+c1)>>C_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((c2+c3)>>C_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((c2-c3)>>C_SHIFT)); dest+=line_size;
    dest[0]=av_clip_uint8_c(dest[0]+((c0-c1)>>C_SHIFT));
}
static inline void idct4row(int16_t *row){
    const int R1=30274,R2=12540,R3=23170,R_SHIFT=11;
    int a0=row[0],a1=row[1],a2=row[2],a3=row[3];
    unsigned c0=(a0+a2)*R3+(1<<(R_SHIFT-1)); unsigned c2=(a0-a2)*R3+(1<<(R_SHIFT-1));
    unsigned c1=(unsigned)(a1*R1+a3*R2); unsigned c3=(unsigned)(a1*R2-a3*R1);
    row[0]=(int)((c0+c1)>>R_SHIFT); row[1]=(int)((c2+c3)>>R_SHIFT); row[2]=(int)((c2-c3)>>R_SHIFT); row[3]=(int)((c0-c1)>>R_SHIFT);
}
static void simple_idct248_put(uint8_t *dest,int line_size,int16_t *block){
    for(int i=0;i<4;i++){ int16_t *ptr=block + i*16; for(int k=0;k<8;k++){ int16_t a0=ptr[k],a1=ptr[8+k]; ptr[k]=a0+a1; ptr[8+k]=a0-a1; } }
    for(int i=0;i<8;i++) idctRowCondDC(block+i*8,0,22725,21407,19266,16383,12873,8867,4520,11,3,1);
    for(int i=0;i<8;i++){ idct4col_put_248(dest+i,2*line_size,block+i); idct4col_put_248(dest+line_size+i,2*line_size,block+8+i); }
}
static void simple_idct84_add(uint8_t *dest,int line_size,int16_t *block){
    for(int i=0;i<4;i++) idctRowCondDC(block+i*8,0,22725,21407,19266,16383,12873,8867,4520,11,3,1);
    for(int i=0;i<8;i++) idct4col_add_wmv(dest+i,line_size,block+i);
}
static void simple_idct48_add(uint8_t *dest,int line_size,int16_t *block){
    for(int i=0;i<8;i++) idct4row(block+i*8);
    for(int i=0;i<4;i++) idctSparseColAdd(dest+i,line_size,block+i,22725,21407,19266,16383,12873,8867,4520,20);
}
static void simple_idct44_add(uint8_t *dest,int line_size,int16_t *block){
    for(int i=0;i<4;i++) idct4row(block+i*8);
    for(int i=0;i<4;i++) idct4col_add_wmv(dest+i,line_size,block+i);
}
"##;
const C_MAIN: &str = r##"
int main(void){
    /* 10-bit */
    {
        uint8_t acc[1024]; size_t off=0; uint32_t s=0x12345678u;
        for(int n=0;n<64;n++){
            int16_t blk[64]; memset(blk,0,sizeof(blk));
            for(int i=0;i<64;i++){ blk[i]=(int16_t)((lcg(&s)>>16) - 32768); }
            /* make some sparse */
            if(n%3==0){ for(int i=32;i<64;i++) blk[i]=0; }
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_idct(b2,22725,21407,19265,16384,12873,8867,4520,12,19,2,1);
            if(off+128<=sizeof(acc)){ memcpy(acc+off,b2,128); off+=128; }
        }
        print_hash("idct10",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0x22345678u;
        for(int n=0;n<32;n++){
            int16_t blk[64]; uint8_t dest[64*16]; memset(dest,(int)(lcg(&s)&0xff),sizeof(dest));
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16) - 32768);
            if(n%4==0){ memset(blk,0,sizeof(blk)); blk[0]=(int16_t)(lcg(&s)&0x3ff); }
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_put(dest,16,b2,22725,21407,19265,16384,12873,8867,4520,12,19,2,1);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("put10",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0x32345678u;
        for(int n=0;n<32;n++){
            int16_t blk[64]; uint8_t dest[64*16]; for(int i=0;i<64*16;i++) dest[i]=(uint8_t)lcg(&s);
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16) - 32768);
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_add(dest,16,b2,22725,21407,19265,16384,12873,8867,4520,12,19,2,1);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("add10",acc,off);
    }
    /* 12-bit */
    {
        uint8_t acc[1024]; size_t off=0; uint32_t s=0x42345678u;
        for(int n=0;n<64;n++){
            int16_t blk[64]; memset(blk,0,sizeof(blk));
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16) - 32768);
            if(n%3==0){ for(int i=32;i<64;i++) blk[i]=0; }
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_idct(b2,45451,42813,38531,32767,25746,17734,9041,16,17,-1,1);
            if(off+128<=sizeof(acc)){ memcpy(acc+off,b2,128); off+=128; }
        }
        print_hash("idct12",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0x52345678u;
        for(int n=0;n<32;n++){
            int16_t blk[64]; uint8_t dest[64*16]; memset(dest,(int)(lcg(&s)&0xff),sizeof(dest));
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16) - 32768);
            if(n%4==0){ memset(blk,0,sizeof(blk)); blk[0]=(int16_t)(lcg(&s)&0xfff); }
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_put(dest,16,b2,45451,42813,38531,32767,25746,17734,9041,16,17,-1,1);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("put12",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0x62345678u;
        for(int n=0;n<32;n++){
            int16_t blk[64]; uint8_t dest[64*16]; for(int i=0;i<64*16;i++) dest[i]=(uint8_t)lcg(&s);
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16) - 32768);
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_add(dest,16,b2,45451,42813,38531,32767,25746,17734,9041,16,17,-1,1);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("add12",acc,off);
    }
    /* int32_10bit (put only in C template; no DC shortcut) */
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0x72345678u;
        for(int n=0;n<32;n++){
            int16_t blk[64]; uint8_t dest[64*16]; memset(dest,(int)(lcg(&s)&0xff),sizeof(dest));
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16) - 32768);
            if(n%4==0){ memset(blk,0,sizeof(blk)); blk[0]=(int16_t)(lcg(&s)&0x3ff); }
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_put(dest,16,b2,22725,21407,19265,16384,12873,8867,4520,13,21,2,0);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("put10_32",acc,off);
    }
    /* DC-only cases for 10/12/int32_10bit (important: int32 has no DC shortcut) */
    {
        uint8_t acc[1024]; size_t off=0; uint32_t s=0x82345678u;
        for(int n=0;n<64;n++){
            int16_t blk[64]; memset(blk,0,sizeof(blk)); blk[0]=(int16_t)((lcg(&s)>>20) - 2048);
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_idct(b2,22725,21407,19265,16384,12873,8867,4520,12,19,2,1);
            if(off+128<=sizeof(acc)){ memcpy(acc+off,b2,128); off+=128; }
        }
        print_hash("idct10_dc",acc,off);
    }
    {
        uint8_t acc[1024]; size_t off=0; uint32_t s=0x92345678u;
        for(int n=0;n<64;n++){
            int16_t blk[64]; memset(blk,0,sizeof(blk)); blk[0]=(int16_t)((lcg(&s)>>20) - 2048);
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_idct(b2,45451,42813,38531,32767,25746,17734,9041,16,17,-1,1);
            if(off+128<=sizeof(acc)){ memcpy(acc+off,b2,128); off+=128; }
        }
        print_hash("idct12_dc",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0xA2345678u;
        for(int n=0;n<32;n++){
            int16_t blk[64]; uint8_t dest[64*16]; memset(dest,(int)(lcg(&s)&0xff),sizeof(dest));
            memset(blk,0,sizeof(blk)); blk[0]=(int16_t)((lcg(&s)>>20) - 2048);
            int16_t b2[64]; memcpy(b2,blk,sizeof(blk));
            do_put(dest,16,b2,22725,21407,19265,16384,12873,8867,4520,13,21,2,0);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("put10_32_dc",acc,off);
    }
    /* 248/84/48/44 */
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0xB2345678u;
        for(int n=0;n<16;n++){
            int16_t blk[64]; uint8_t dest[64*16]; memset(dest,(int)(lcg(&s)&0xff),sizeof(dest));
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16)-32768);
            simple_idct248_put(dest,16,blk);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("idct248_put",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0xC2345678u;
        for(int n=0;n<16;n++){
            int16_t blk[64]; uint8_t dest[64*16]; for(int i=0;i<64*16;i++) dest[i]=(uint8_t)lcg(&s);
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16)-32768);
            simple_idct84_add(dest,16,blk);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("idct84_add",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0xD2345678u;
        for(int n=0;n<16;n++){
            int16_t blk[64]; uint8_t dest[64*16]; for(int i=0;i<64*16;i++) dest[i]=(uint8_t)lcg(&s);
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16)-32768);
            simple_idct48_add(dest,16,blk);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("idct48_add",acc,off);
    }
    {
        uint8_t acc[4096]; size_t off=0; uint32_t s=0xE2345678u;
        for(int n=0;n<16;n++){
            int16_t blk[64]; uint8_t dest[64*16]; for(int i=0;i<64*16;i++) dest[i]=(uint8_t)lcg(&s);
            for(int i=0;i<64;i++) blk[i]=(int16_t)((lcg(&s)>>16)-32768);
            simple_idct44_add(dest,16,blk);
            if(off+256<=sizeof(acc)){ memcpy(acc+off,dest,256); off+=256; }
        }
        print_hash("idct44_add",acc,off);
    }
    return 0;
}
"##;

fn run_c() -> Option<BTreeMap<String,String>> {
    let src = format!("{}{}", C_HARNESS, C_MAIN);
    let out = compile_and_run(&src, "core12_simple_idct")?;
    Some(parse_kv(&out))
}

#[test]
fn oracle_core12_simple_idct_10_12_int32_and_248() {
    let Some(kv) = run_c() else { eprintln!("SKIP: no gcc"); return; };

    // 10-bit idct
    {
        let mut acc = [0u8; 1024]; let mut off = 0usize; let mut s: u32 = 0x12345678;
        for n in 0..64 {
            let mut blk = [0i16;64];
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            if n%3==0 { for i in 32..64 { blk[i]=0; } }
            rustmpeg_codec_core::simple_idct::ff_simple_idct_int16_10bit(&mut blk);
            if off+128 <= acc.len() { let mut tmp=[0u8;128]; blk_to_bytes(&blk,&mut tmp); acc[off..off+128].copy_from_slice(&tmp); off+=128; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("idct10").map(|s|s.as_str()), Some(h.as_str()), "idct10 mismatch rust={h} c={:?}", kv.get("idct10"));
    }
    // 10-bit put
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0x22345678;
        for n in 0..32 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            let fill = (lcg_next(&mut s) & 0xff) as u8; for v in dest.iter_mut() { *v = fill; }
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            if n%4==0 { blk = [0i16;64]; blk[0] = (lcg_next(&mut s) & 0x3ff) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct_put_int16_10bit(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("put10").map(|s|s.as_str()), Some(h.as_str()), "put10 mismatch rust={h} c={:?}", kv.get("put10"));
    }
    // 10-bit add
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0x32345678;
        for _n in 0..32 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            for v in dest.iter_mut() { *v = lcg_next(&mut s) as u8; }
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct_add_int16_10bit(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("add10").map(|s|s.as_str()), Some(h.as_str()), "add10 mismatch rust={h} c={:?}", kv.get("add10"));
    }
    // 12-bit idct
    {
        let mut acc = [0u8; 1024]; let mut off = 0usize; let mut s: u32 = 0x42345678;
        for n in 0..64 {
            let mut blk = [0i16;64];
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            if n%3==0 { for i in 32..64 { blk[i]=0; } }
            rustmpeg_codec_core::simple_idct::ff_simple_idct_int16_12bit(&mut blk);
            if off+128 <= acc.len() { let mut tmp=[0u8;128]; blk_to_bytes(&blk,&mut tmp); acc[off..off+128].copy_from_slice(&tmp); off+=128; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("idct12").map(|s|s.as_str()), Some(h.as_str()), "idct12 mismatch rust={h} c={:?}", kv.get("idct12"));
    }
    // 12-bit put
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0x52345678;
        for n in 0..32 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            let fill = (lcg_next(&mut s) & 0xff) as u8; for v in dest.iter_mut() { *v = fill; }
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            if n%4==0 { blk = [0i16;64]; blk[0] = (lcg_next(&mut s) & 0xfff) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct_put_int16_12bit(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("put12").map(|s|s.as_str()), Some(h.as_str()), "put12 mismatch rust={h} c={:?}", kv.get("put12"));
    }
    // 12-bit add
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0x62345678;
        for _n in 0..32 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            for v in dest.iter_mut() { *v = lcg_next(&mut s) as u8; }
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct_add_int16_12bit(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("add12").map(|s|s.as_str()), Some(h.as_str()), "add12 mismatch rust={h} c={:?}", kv.get("add12"));
    }
    // int32_10bit put (C has no DC shortcut)
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0x72345678;
        for n in 0..32 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            let fill = (lcg_next(&mut s) & 0xff) as u8; for v in dest.iter_mut() { *v = fill; }
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            if n%4==0 { blk = [0i16;64]; blk[0] = (lcg_next(&mut s) & 0x3ff) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct_put_int32_10bit(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("put10_32").map(|s|s.as_str()), Some(h.as_str()), "put10_32 mismatch rust={h} c={:?}", kv.get("put10_32"));
    }
    // DC-only 10/12/int32
    {
        let mut acc = [0u8; 1024]; let mut off = 0usize; let mut s: u32 = 0x82345678;
        for _ in 0..64 { let mut blk=[0i16;64]; blk[0]=((lcg_next(&mut s)>>20) as i32 - 2048) as i16; rustmpeg_codec_core::simple_idct::ff_simple_idct_int16_10bit(&mut blk); if off+128<=acc.len(){ acc[off..off+128].copy_from_slice(unsafe{std::slice::from_raw_parts(blk.as_ptr() as *const u8,128)}); off+=128; } }
        let h=format!("{:016x}", fnv1a64(&acc[..off])); assert_eq!(kv.get("idct10_dc").map(|s|s.as_str()), Some(h.as_str()), "idct10_dc mismatch");
    }
    {
        let mut acc = [0u8; 1024]; let mut off = 0usize; let mut s: u32 = 0x92345678;
        for _ in 0..64 { let mut blk=[0i16;64]; blk[0]=((lcg_next(&mut s)>>20) as i32 - 2048) as i16; rustmpeg_codec_core::simple_idct::ff_simple_idct_int16_12bit(&mut blk); if off+128<=acc.len(){ acc[off..off+128].copy_from_slice(unsafe{std::slice::from_raw_parts(blk.as_ptr() as *const u8,128)}); off+=128; } }
        let h=format!("{:016x}", fnv1a64(&acc[..off])); assert_eq!(kv.get("idct12_dc").map(|s|s.as_str()), Some(h.as_str()), "idct12_dc mismatch");
    }
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0xA2345678;
        for _ in 0..32 { let mut blk=[0i16;64]; let mut dest=[0u8;64*16]; let fill=(lcg_next(&mut s)&0xff) as u8; for v in dest.iter_mut(){*v=fill;} blk[0]=((lcg_next(&mut s)>>20) as i32 - 2048) as i16; rustmpeg_codec_core::simple_idct::ff_simple_idct_put_int32_10bit(&mut dest,16,&mut blk); if off+256<=acc.len(){ acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; } }
        let h=format!("{:016x}", fnv1a64(&acc[..off])); assert_eq!(kv.get("put10_32_dc").map(|s|s.as_str()), Some(h.as_str()), "put10_32_dc mismatch");
    }

    // 248/84/48/44
    // 248 put
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0xB2345678;
        for _ in 0..16 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            let fill = (lcg_next(&mut s) & 0xff) as u8; for v in dest.iter_mut(){*v=fill;}
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct248_put(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("idct248_put").map(|s|s.as_str()), Some(h.as_str()), "idct248_put mismatch rust={h} c={:?}", kv.get("idct248_put"));
    }
    // 84 add
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0xC2345678;
        for _ in 0..16 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            for v in dest.iter_mut(){*v = lcg_next(&mut s) as u8;}
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct84_add(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("idct84_add").map(|s|s.as_str()), Some(h.as_str()), "idct84_add mismatch rust={h} c={:?}", kv.get("idct84_add"));
    }
    // 48 add
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0xD2345678;
        for _ in 0..16 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            for v in dest.iter_mut(){*v = lcg_next(&mut s) as u8;}
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct48_add(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("idct48_add").map(|s|s.as_str()), Some(h.as_str()), "idct48_add mismatch rust={h} c={:?}", kv.get("idct48_add"));
    }
    // 44 add
    {
        let mut acc = [0u8; 4096]; let mut off = 0usize; let mut s: u32 = 0xE2345678;
        for _ in 0..16 {
            let mut blk = [0i16;64]; let mut dest = [0u8; 64*16];
            for v in dest.iter_mut(){*v = lcg_next(&mut s) as u8;}
            for i in 0..64 { blk[i] = (lcg_next(&mut s) >> 16).wrapping_sub(32768) as i16; }
            rustmpeg_codec_core::simple_idct::ff_simple_idct44_add(&mut dest, 16, &mut blk);
            if off+256 <= acc.len() { acc[off..off+256].copy_from_slice(&dest[..256]); off+=256; }
        }
        let h = format!("{:016x}", fnv1a64(&acc[..off]));
        assert_eq!(kv.get("idct44_add").map(|s|s.as_str()), Some(h.as_str()), "idct44_add mismatch rust={h} c={:?}", kv.get("idct44_add"));
    }
}


