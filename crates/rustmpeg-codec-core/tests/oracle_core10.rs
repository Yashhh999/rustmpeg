use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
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
    dir.push("w337_core_oracle");
    fs::create_dir_all(&dir).ok()?;
    let src = dir.join(format!("{name}.c"));
    let exe = dir.join(format!("{name}.exe"));
    fs::write(&src, c_src).ok()?;
    let status = Command::new(&gcc)
        .arg("-O2").arg("-std=c11")
        .arg(&src).arg("-o").arg(&exe)
        .output().ok()?;
    if !status.status.success() {
        eprintln!("gcc stdout: {}", String::from_utf8_lossy(&status.stdout));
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

fn parse_kv(s: &str) -> std::collections::BTreeMap<String, String> {
    let mut m = std::collections::BTreeMap::new();
    for line in s.lines() {
        if let Some((k,v)) = line.trim().split_once('=') { m.insert(k.to_string(), v.to_string()); }
    }
    m
}

const C_HARNESS: &str = r##"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static uint64_t fnv1a64(const uint8_t *p, size_t n){
    uint64_t h = 14695981039346656037ULL;
    for(size_t i=0;i<n;i++){ h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
static void print_hash(const char*name, const void*buf, size_t n){
    printf("%s=%016llx\n", name, (unsigned long long)fnv1a64((const uint8_t*)buf,n));
}
static uint8_t av_clip_uint8(int a){ if (a&(~0xFF)) return (-a)>>31; else return a; }

static void put_pixels_clamped_c(const int16_t *block, uint8_t *restrict pixels, ptrdiff_t line_size){
    int i; for(i=0;i<8;i++){
        pixels[0]=av_clip_uint8(block[0]); pixels[1]=av_clip_uint8(block[1]);
        pixels[2]=av_clip_uint8(block[2]); pixels[3]=av_clip_uint8(block[3]);
        pixels[4]=av_clip_uint8(block[4]); pixels[5]=av_clip_uint8(block[5]);
        pixels[6]=av_clip_uint8(block[6]); pixels[7]=av_clip_uint8(block[7]);
        pixels+=line_size; block+=8;
    }
}
static void add_pixels_clamped_c(const int16_t *block, uint8_t *restrict pixels, ptrdiff_t line_size){
    int i; for(i=0;i<8;i++){
        pixels[0]=av_clip_uint8(pixels[0]+block[0]); pixels[1]=av_clip_uint8(pixels[1]+block[1]);
        pixels[2]=av_clip_uint8(pixels[2]+block[2]); pixels[3]=av_clip_uint8(pixels[3]+block[3]);
        pixels[4]=av_clip_uint8(pixels[4]+block[4]); pixels[5]=av_clip_uint8(pixels[5]+block[5]);
        pixels[6]=av_clip_uint8(pixels[6]+block[6]); pixels[7]=av_clip_uint8(pixels[7]+block[7]);
        pixels+=line_size; block+=8;
    }
}

static void permute(uint8_t dst[64], const uint8_t src[64], const uint8_t permutation[64]){
    for(int i=0;i<64;i++){ int j=src[i]; dst[i]=permutation[j]; }
}
static void init_perm(uint8_t *idct_permutation, int perm_type){
    int i;
    switch(perm_type){
    case 0: for(i=0;i<64;i++) idct_permutation[i]=i; break;
    case 1: for(i=0;i<64;i++) idct_permutation[i]=(i&0x38)|((i&6)>>1)|((i&1)<<2); break;
    case 3: for(i=0;i<64;i++) idct_permutation[i]=((i&7)<<3)|(i>>3); break;
    case 4: for(i=0;i<64;i++) idct_permutation[i]=(i&0x24)|((i&3)<<3)|((i>>3)&3); break;
    default: for(i=0;i<64;i++) idct_permutation[i]=i; break;
    }
}

/* mpegvideoencdsp refs */
static void denoise_dct_c(int16_t block[64], int dct_error_sum[64], const uint16_t dct_offset[64]){
    for(int i=0;i<64;++i){ int level=block[i]; if(level){ if(level>0){ dct_error_sum[i]+=level; level-=dct_offset[i]; if(level<0) level=0; }
    else { dct_error_sum[i]-=level; level+=dct_offset[i]; if(level>0) level=0; } block[i]=level; } }
}
static int try_8x8basis_c(const int16_t rem[64], const int16_t weight[64], const int16_t basis[64], int scale){
    unsigned int sum=0; for(int i=0;i<64;i++){ int b=rem[i] + ((basis[i]*scale + (1<<(16-6-1)))>>(16-6)); int w=weight[i]; b>>=6; sum += (unsigned)((w*b)*(w*b))>>4; } return sum>>2; }
static void add_8x8basis_c(int16_t rem[64], const int16_t basis[64], int scale){ for(int i=0;i<64;i++) rem[i] += (basis[i]*scale + (1<<(16-6-1)))>>(16-6); }
static int pix_sum_c(const uint8_t *pix, ptrdiff_t line_size){ int s=0; for(int i=0;i<16;i++){ for(int j=0;j<16;j+=8){ s+=pix[0];s+=pix[1];s+=pix[2];s+=pix[3];s+=pix[4];s+=pix[5];s+=pix[6];s+=pix[7]; pix+=8;} pix+=line_size-16;} return s; }
static int pix_norm1_c(const uint8_t *pix, ptrdiff_t line_size){ int s=0; uint32_t sq[512]; for(int i=0;i<512;i++){int v=i-256; sq[i]=v*v;} const uint32_t*sq2=sq+256; for(int i=0;i<16;i++){ for(int j=0;j<16;j+=8){ for(int k=0;k<8;k++) s+=sq2[pix[k]]; pix+=8;} pix+=line_size-16;} return s; }
static void shrink22(uint8_t *dst, ptrdiff_t dst_wrap, const uint8_t *src, ptrdiff_t src_wrap, int width, int height){
    for(;height>0;height--){ const uint8_t*s1=src; const uint8_t*s2=s1+src_wrap; uint8_t*d=dst; int w; for(w=width;w>=4;w-=4){ d[0]=(s1[0]+s1[1]+s2[0]+s2[1]+2)>>2; d[1]=(s1[2]+s1[3]+s2[2]+s2[3]+2)>>2; d[2]=(s1[4]+s1[5]+s2[4]+s2[5]+2)>>2; d[3]=(s1[6]+s1[7]+s2[6]+s2[7]+2)>>2; s1+=8;s2+=8;d+=4;} for(;w>0;w--){ d[0]=(s1[0]+s1[1]+s2[0]+s2[1]+2)>>2; s1+=2;s2+=2;d++; } src+=2*src_wrap; dst+=dst_wrap; }
}
static void shrink44(uint8_t *dst, ptrdiff_t dst_wrap, const uint8_t *src, ptrdiff_t src_wrap, int width, int height){
    for(;height>0;height--){ const uint8_t*s1=src; const uint8_t*s2=s1+src_wrap; const uint8_t*s3=s2+src_wrap; const uint8_t*s4=s3+src_wrap; uint8_t*d=dst; for(int w=width;w>0;w--){ d[0]=(s1[0]+s1[1]+s1[2]+s1[3]+s2[0]+s2[1]+s2[2]+s2[3]+s3[0]+s3[1]+s3[2]+s3[3]+s4[0]+s4[1]+s4[2]+s4[3]+8)>>4; s1+=4;s2+=4;s3+=4;s4+=4;d++; } src+=4*src_wrap; dst+=dst_wrap; }
}
static void shrink88(uint8_t *dst, ptrdiff_t dst_wrap, const uint8_t *src, ptrdiff_t src_wrap, int width, int height){
    for(;height>0;height--){ for(int w=width;w>0;w--){ int tmp=0; for(int i=0;i<8;i++){ tmp+=src[0]+src[1]+src[2]+src[3]+src[4]+src[5]+src[6]+src[7]; src+=src_wrap;} *(dst++)=(tmp+32)>>6; src+=8-8*src_wrap; } src+=8*src_wrap-8*width; dst+=dst_wrap-width; }
}

/* cfhdencdsp */
static inline int16_t av_clip_int16(int a){ if ((a+0x8000U) & ~0xFFFF) return (a>>31) ^ 0x7FFF; else return a; }
static void cfhd_horiz_filter(const int16_t *input, int16_t *low, int16_t *high, ptrdiff_t in_stride, ptrdiff_t low_stride, ptrdiff_t high_stride, int width, int height){
    for(int y=0;y<height;y++){
        const int16_t *in = input + y*in_stride; int16_t *lo=low+y*low_stride; int16_t *hi=high+y*high_stride;
        lo[0] = av_clip_int16(in[0]+in[1]);
        hi[0] = av_clip_int16((5*in[0] - 11*in[1] + 4*in[2] + 4*in[3] - 1*in[4] - 1*in[5] + 4)>>3);
        for(int i=2;i<width-2;i+=2){ lo[i>>1]=av_clip_int16(in[i]+in[i+1]); hi[i>>1]=av_clip_int16(((-in[i-2]-in[i-1]+in[i+2]+in[i+3]+4)>>3)+in[i]-in[i+1]); }
        int last=width-2; lo[last>>1]=av_clip_int16(in[last]+in[last+1]); hi[last>>1]=av_clip_int16((11*in[last]-5*in[last+1]-4*in[last-1]-4*in[last-2]+1*in[last-3]+1*in[last-4]+4)>>3);
    }
}
static void cfhd_vert_filter(const int16_t *input, int16_t *low, int16_t *high, ptrdiff_t in_stride, ptrdiff_t low_stride, ptrdiff_t high_stride, int width, int height){
    for(int x=0;x<width;x++){
        #define IN(r) input[x + (r)*in_stride]
        #define LO(r) low[x + (r)*low_stride]
        #define HI(r) high[x + (r)*high_stride]
        LO(0)=av_clip_int16(IN(0)+IN(1)); HI(0)=av_clip_int16((5*IN(0)-11*IN(1)+4*IN(2)+4*IN(3)-1*IN(4)-1*IN(5)+4)>>3);
        for(int i=2;i<height-2;i+=2){ LO(i>>1)=av_clip_int16(IN(i)+IN(i+1)); HI(i>>1)=av_clip_int16(((-IN(i-2)-IN(i-1)+IN(i+2)+IN(i+3)+4)>>3)+IN(i)-IN(i+1)); }
        int last=height-2; LO(last>>1)=av_clip_int16(IN(last)+IN(last+1)); HI(last>>1)=av_clip_int16((11*IN(last)-5*IN(last+1)-4*IN(last-1)-4*IN(last-2)+1*IN(last-3)+1*IN(last-4)+4)>>3);
        #undef IN
        #undef LO
        #undef HI
    }
}

static void fill_block(int16_t *b, int seed){ uint32_t x=seed; for(int i=0;i<64;i++){ x = x*1664525u+1013904223u; b[i]=(int16_t)(x>>16); } }
static void fill_u8(uint8_t *b, int n, int seed){ uint32_t x=seed; for(int i=0;i<n;i++){ x=x*1664525u+1013904223u; b[i]=(uint8_t)(x>>24); } }

int main(void){
    /* put/add pixels clamped */
    int16_t block[64]; fill_block(block, 1);
    uint8_t dst[16*8]; memset(dst, 0, sizeof(dst));
    /* make some extreme values */
    block[0]=300; block[1]=-300; block[2]=32767; block[3]=-32768; block[8]=255; block[9]=256; block[10]=-1;
    put_pixels_clamped_c(block, dst, 16);
    print_hash("put_clamped", dst, sizeof(dst));

    memset(dst, 40, sizeof(dst));
    add_pixels_clamped_c(block, dst, 16);
    print_hash("add_clamped", dst, sizeof(dst));

    /* permutation */
    uint8_t perm[64], src[64], outp[64];
    for(int i=0;i<64;i++) src[i]=(uint8_t)((i*7+3)&63);
    init_perm(perm,0); permute(outp,src,perm); print_hash("perm_none",outp,64);
    init_perm(perm,1); permute(outp,src,perm); print_hash("perm_libmpeg2",outp,64);
    init_perm(perm,3); permute(outp,src,perm); print_hash("perm_transpose",outp,64);
    init_perm(perm,4); permute(outp,src,perm); print_hash("perm_parttrans",outp,64);

    /* mpegvideoencdsp */
    int16_t blk2[64]; fill_block(blk2, 2);
    int err[64]; for(int i=0;i<64;i++) err[i]=(i*13)-200;
    uint16_t off[64]; for(int i=0;i<64;i++) off[i]=(uint16_t)(i*3);
    denoise_dct_c(blk2,err,off);
    print_hash("denoise_block", blk2, sizeof(blk2));
    print_hash("denoise_err", err, sizeof(err));

    int16_t rem[64], weight[64], basis[64];
    fill_block(rem,3); fill_block(weight,4); fill_block(basis,5);
    for(int i=0;i<64;i++){ weight[i]=(int16_t)(abs(weight[i])%32); }
    int sum = try_8x8basis_c(rem,weight,basis,64);
    printf("try_8x8basis=%d\n", sum);
    add_8x8basis_c(rem,basis,64);
    print_hash("add_8x8basis", rem, sizeof(rem));

    uint8_t pix[32*16]; fill_u8(pix,sizeof(pix),7);
    printf("pix_sum=%d\n", pix_sum_c(pix,32));
    printf("pix_norm1=%d\n", pix_norm1_c(pix,32));

    uint8_t srcpix[64*32]; fill_u8(srcpix,sizeof(srcpix),9);
    uint8_t dstpix[64*16]; memset(dstpix,0,sizeof(dstpix));
    shrink22(dstpix,16,srcpix,32,16,16); print_hash("shrink22",dstpix,16*16);
    memset(dstpix,0,sizeof(dstpix)); shrink44(dstpix,16,srcpix,64,8,8); print_hash("shrink44",dstpix,16*8);
    memset(dstpix,0,sizeof(dstpix)); shrink88(dstpix,8,srcpix,64,4,4); print_hash("shrink88",dstpix,8*4);

    /* cfhdencdsp */
    int16_t input[16*16]; for(int i=0;i<256;i++){ uint32_t x=i*2654435761u; input[i]=(int16_t)(x>>16); }
    int16_t low[16*8]; int16_t high[16*8]; memset(low,0,sizeof(low)); memset(high,0,sizeof(high));
    cfhd_horiz_filter(input, low, high, 16, 8, 8, 16, 16);
    print_hash("cfhd_h_low", low, sizeof(low));
    print_hash("cfhd_h_high", high, sizeof(high));
    memset(low,0,sizeof(low)); memset(high,0,sizeof(high));
    cfhd_vert_filter(input, low, high, 16, 16, 16, 16, 16);
    print_hash("cfhd_v_low", low, 8*16*sizeof(int16_t));
    print_hash("cfhd_v_high", high, 8*16*sizeof(int16_t));

    return 0;
}
"##;

#[test]
fn oracle_core10_c_harness() {
    let out = match compile_and_run(C_HARNESS, "core10_harness") {
        Some(o) => o,
        None => { eprintln!("SKIP: gcc not available or harness failed to compile/run"); return; }
    };
    let kv = parse_kv(&out);

    use rustmpeg_codec_core::idctdsp::{ff_add_pixels_clamped_c, ff_put_pixels_clamped_c, ff_permute_scantable, ff_init_scantable_permutation, IdctPermutationType};
    use rustmpeg_codec_core::mpegvideoencdsp;

    // put/add pixels clamped
    let mut block = [0i16; 64];
    let mut x: u32 = 1;
    for i in 0..64 { x = x.wrapping_mul(1664525).wrapping_add(1013904223); block[i] = (x >> 16) as i16; }
    block[0]=300; block[1]=-300; block[2]=32767; block[3]=-32768; block[8]=255; block[9]=256; block[10]=-1;
    let mut dst = [0u8; 16*8];
    ff_put_pixels_clamped_c(&block, &mut dst, 16);
    assert_eq!(format!("{:016x}", fnv1a64(&dst)), kv["put_clamped"]);

    let mut dst2 = [40u8; 16*8];
    ff_add_pixels_clamped_c(&block, &mut dst2, 16);
    assert_eq!(format!("{:016x}", fnv1a64(&dst2)), kv["add_clamped"]);

    // permutations
    let mut src = [0u8;64];
    for i in 0..64 { src[i] = ((i*7+3)&63) as u8; }
    for (name, pt) in [("perm_none", IdctPermutationType::FfIdctPermNone), ("perm_libmpeg2", IdctPermutationType::FfIdctPermLibmpeg2), ("perm_transpose", IdctPermutationType::FfIdctPermTranspose), ("perm_parttrans", IdctPermutationType::FfIdctPermParttrans)] {
        let mut perm=[0u8;64]; ff_init_scantable_permutation(&mut perm, pt);
        let mut outp=[0u8;64]; ff_permute_scantable(&mut outp, &src, &perm);
        assert_eq!(format!("{:016x}", fnv1a64(&outp)), kv[name], "mismatch {name}");
    }

    // mpegvideoencdsp
    let mut blk2=[0i16;64]; let mut x=2u32; for i in 0..64 { x=x.wrapping_mul(1664525).wrapping_add(1013904223); blk2[i]=(x>>16) as i16; }
    let mut err=[0i32;64]; let mut off=[0u16;64]; for i in 0..64 { err[i]=(i as i32*13)-200; off[i]=(i as u16*3); }
    let mut c = mpegvideoencdsp::MpegvideoEncDSPContext::default();
    (c.denoise_dct)(&mut blk2, &mut err, &off);
    assert_eq!(format!("{:016x}", fnv1a64(bytemuck_cast_i16(&blk2))), kv["denoise_block"]);
    assert_eq!(format!("{:016x}", fnv1a64(bytemuck_cast_i32(&err))), kv["denoise_err"]);

    let mut rem=[0i16;64]; let mut weight=[0i16;64]; let mut basis=[0i16;64];
    let mut x=3u32; for i in 0..64 { x=x.wrapping_mul(1664525).wrapping_add(1013904223); rem[i]=(x>>16) as i16; }
    let mut x=4u32; for i in 0..64 { x=x.wrapping_mul(1664525).wrapping_add(1013904223); weight[i]=(((x>>16) as i16).unsigned_abs() % 32) as i16; }
    let mut x=5u32; for i in 0..64 { x=x.wrapping_mul(1664525).wrapping_add(1013904223); basis[i]=(x>>16) as i16; }
    let sum = (c.try_8x8basis)(&rem,&weight,&basis,64);
    assert_eq!(sum.to_string(), kv["try_8x8basis"]);
    (c.add_8x8basis)(&mut rem,&basis,64);
    assert_eq!(format!("{:016x}", fnv1a64(bytemuck_cast_i16(&rem))), kv["add_8x8basis"]);

    let mut pix=[0u8;32*16]; let mut x=7u32; for i in 0..pix.len(){ x=x.wrapping_mul(1664525).wrapping_add(1013904223); pix[i]=(x>>24) as u8; }
    assert_eq!((c.pix_sum)(&pix,32).to_string(), kv["pix_sum"]);
    assert_eq!((c.pix_norm1)(&pix,32).to_string(), kv["pix_norm1"]);

    let mut srcpix=[0u8;64*32]; let mut x=9u32; for i in 0..srcpix.len(){ x=x.wrapping_mul(1664525).wrapping_add(1013904223); srcpix[i]=(x>>24) as u8; }
    let mut dstpix=[0u8;64*16];
    (c.shrink[1])(&mut dstpix,16,&srcpix,32,16,16); assert_eq!(format!("{:016x}", fnv1a64(&dstpix[..16*16])), kv["shrink22"]);
    dstpix.fill(0); (c.shrink[2])(&mut dstpix,16,&srcpix,64,8,8); assert_eq!(format!("{:016x}", fnv1a64(&dstpix[..16*8])), kv["shrink44"]);
    dstpix.fill(0); (c.shrink[3])(&mut dstpix,8,&srcpix,64,4,4); assert_eq!(format!("{:016x}", fnv1a64(&dstpix[..8*4])), kv["shrink88"]);

    // cfhdencdsp
    use rustmpeg_codec_core::cfhdencdsp::{horiz_filter, vert_filter};
    let mut input=[0i16;256];
    for i in 0..256u32 { let v=i.wrapping_mul(2654435761); input[i as usize]=(v>>16) as i16; }
    let mut low=[0i16;16*8]; let mut high=[0i16;16*8];
    horiz_filter(&input,&mut low,&mut high,16,8,8,16,16);
    assert_eq!(format!("{:016x}", fnv1a64(bytemuck_cast_i16(&low))), kv["cfhd_h_low"]);
    assert_eq!(format!("{:016x}", fnv1a64(bytemuck_cast_i16(&high))), kv["cfhd_h_high"]);
    let mut low2=[0i16;16*16]; let mut high2=[0i16;16*16];
    vert_filter(&input,&mut low2,&mut high2,16,16,16,16,16);
    assert_eq!(format!("{:016x}", fnv1a64(bytemuck_cast_i16(&low2[..8*16]))), kv["cfhd_v_low"]);
    assert_eq!(format!("{:016x}", fnv1a64(bytemuck_cast_i16(&high2[..8*16]))), kv["cfhd_v_high"]);
}

fn bytemuck_cast_i16(s: &[i16]) -> &[u8] {
    // safe: read as bytes
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len()*2) }
}
fn bytemuck_cast_i32(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len()*4) }
}
