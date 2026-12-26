use rustmpeg_format_core::demux_utils::{
    ff_add_param_change_bytes, ff_find_stream_index_by_id, ff_generate_avci_extradata,
    ff_itunes_parse_smpb, AvFieldOrder,
};
use rustmpeg_format_core::mux_utils::{ff_parse_creation_time_metadata, ff_standardize_creation_time};
use rustmpeg_util::opt::{av_dict_get, av_dict_set, AVDictionary, AV_DICT_IGNORE_SUFFIX};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static CTR: AtomicUsize = AtomicUsize::new(0);

fn tmp_dir() -> PathBuf {
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir()
        .join("opencode")
        .join(format!(
            "rustmpeg_fmtcore13_{}_{}_{n}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
    fs::create_dir_all(&p).unwrap();
    p
}

fn find_gcc() -> Option<PathBuf> {
    // Prefer explicit common locations on Windows.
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
    // Fall back to PATH.
    for name in ["gcc", "cc"] {
        if let Ok(out) = Command::new(name).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(name));
            }
        }
    }
    None
}

fn run_c_harness(src: &str, args: &[&str]) -> Option<String> {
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
    let out = Command::new(&exe_path).args(args).output().ok()?;
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    fs::remove_dir_all(&dir).ok();
    Some(s)
}

#[test]
fn oracle_itunes_parse_smpb() {
    // Verbatim logic from libavformat/demux_utils.c (ff_itunes_parse_smpb).
    let harness = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include <ctype.h>

#define AVERROR_INVALIDDATA (-1094995529)
#define SMPB_MAX_SAMPLES ((int64_t)1 << 40)

static int av_isxdigit_c(int c){ return isxdigit(c); }

static int ff_itunes_parse_smpb_c(const char *value, int64_t *priming,
                                  int64_t *remainder, int64_t *samples)
{
    uint64_t reserved, p, r, s;
    int endv[4];

    /* 16 digits is the widest an uint64_t can take, and what the tag writes. */
    if (sscanf(value, "%16"SCNx64"%n %16"SCNx64"%n %16"SCNx64"%n %16"SCNx64"%n",
               &reserved, &endv[0], &p, &endv[1], &r, &endv[2], &s, &endv[3]) != 4)
        return AVERROR_INVALIDDATA;

    /* A field cut short at 16 digits would shift every field after it. */
    for (int i = 0; i < 4; i++)
        if (av_isxdigit_c(value[endv[i]]))
            return AVERROR_INVALIDDATA;

    if (p > (uint64_t)SMPB_MAX_SAMPLES || r > (uint64_t)SMPB_MAX_SAMPLES || s > (uint64_t)SMPB_MAX_SAMPLES)
        return AVERROR_INVALIDDATA;

    *priming   = (int64_t)p;
    *remainder = (int64_t)r;
    *samples   = (int64_t)s;

    return 0;
}

static void run(const char *v){
    int64_t p=0,r=0,s=0;
    int ret = ff_itunes_parse_smpb_c(v,&p,&r,&s);
    if(ret==0) printf("OK %lld %lld %lld\n", (long long)p,(long long)r,(long long)s);
    else printf("ERR %d\n", ret);
}

int main(void){
    run("00000000 00000840 000001E4 000000000028B400");
    run("00000000 00000000 00000000 0000000000000001");
    run("00000000 00000010 00000020 0000000000000030");
    run("0000000000000001 0000000000000002 0000000000000003 0000000000000004");
    run("bad");
    run("00000000 00000000 00000000");
    run("ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff");
    run("00000000 00000840 000001E4 000000000028B400 trailing");
    return 0;
}
"#;
    let Some(out) = run_c_harness(harness, &[]) else {
        eprintln!("SKIP: gcc not available");
        return;
    };
    let mut rust_out = String::new();
    for v in [
        "00000000 00000840 000001E4 000000000028B400",
        "00000000 00000000 00000000 0000000000000001",
        "00000000 00000010 00000020 0000000000000030",
        "0000000000000001 0000000000000002 0000000000000003 0000000000000004",
        "bad",
        "00000000 00000000 00000000",
        "ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff",
        "00000000 00000840 000001E4 000000000028B400 trailing",
    ] {
        match ff_itunes_parse_smpb(v) {
            Ok((p, r, s)) => rust_out.push_str(&format!("OK {p} {r} {s}\n")),
            Err(e) => rust_out.push_str(&format!("ERR {e}\n")),
        }
    }
    assert_eq!(rust_out.replace("\r\n","\n"), out.replace("\r\n","\n"));
}

#[test]
fn oracle_add_param_change_bytes() {
    // Verbatim payload layout from ff_add_param_change in demux_utils.c.
    let harness = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void put_le32(uint8_t **p, uint32_t v){ memcpy(*p,&v,4); *p+=4; }
static void put_le64(uint8_t **p, uint64_t v){ memcpy(*p,&v,8); *p+=8; }
static void put_le32s(uint8_t **p, int32_t v){ memcpy(*p,&v,4); *p+=4; }

static void emit(int has_ch, int32_t channels, int has_cl, uint64_t cl,
                 int has_sr, int32_t sr, int has_wh, int32_t w, int32_t h){
    uint32_t flags = 0; int size = 4;
    if(has_ch){ size+=4; flags|=0x0001; }
    if(has_cl){ size+=8; flags|=0x0002; }
    if(has_sr){ size+=4; flags|=0x0004; }
    if(has_wh){ size+=8; flags|=0x0008; }
    uint8_t buf[64]; uint8_t *p=buf;
    put_le32(&p, flags);
    if(has_ch) put_le32s(&p, channels);
    if(has_cl) put_le64(&p, cl);
    if(has_sr) put_le32s(&p, sr);
    if(has_wh){ put_le32s(&p,w); put_le32s(&p,h); }
    printf("SIZE %d:", size);
    for(int i=0;i<size;i++) printf(" %02x", buf[i]);
    printf("\n");
}

int main(void){
    emit(0,0,0,0,1,48000,0,0,0);
    emit(0,0,0,0,0,0,1,1920,1080);
    emit(1,2,1,3,1,44100,1,320,240);
    emit(0,0,0,0,0,0,0,0,0);
    return 0;
}
"#;
    let Some(out) = run_c_harness(harness, &[]) else {
        eprintln!("SKIP: gcc not available");
        return;
    };

    fn fmt(bytes: &[u8]) -> String {
        let mut s = format!("SIZE {}:", bytes.len());
        for b in bytes {
            s.push_str(&format!(" {:02x}", b));
        }
        s.push('\n');
        s
    }

    let mut rust_out = String::new();
    rust_out.push_str(&fmt(&ff_add_param_change_bytes(None, None, Some(48000), None, None)));
    rust_out.push_str(&fmt(&ff_add_param_change_bytes(None, None, None, Some(1920), Some(1080))));
    rust_out.push_str(&fmt(&ff_add_param_change_bytes(Some(2), Some(3), Some(44100), Some(320), Some(240))));
    rust_out.push_str(&fmt(&ff_add_param_change_bytes(None, None, None, None, None)));
    assert_eq!(rust_out.replace("\r\n","\n"), out.replace("\r\n","\n"));
}

#[test]
fn avci_extradata_tables() {
    // Deterministic table selection; lengths and key markers match C tables.
    let p = ff_generate_avci_extradata(1920, AvFieldOrder::Progressive).unwrap();
    assert_eq!(p.len(), 81);
    assert_eq!(&p[0..4], &[0,0,0,1]);
    assert_eq!(p[4], 0x67);

    let i = ff_generate_avci_extradata(1920, AvFieldOrder::Tt).unwrap();
    assert_eq!(i.len(), 97);
    assert_ne!(p, i);

    let p50 = ff_generate_avci_extradata(1440, AvFieldOrder::Progressive).unwrap();
    let i50 = ff_generate_avci_extradata(1440, AvFieldOrder::Bb).unwrap();
    assert_eq!(p50.len(), 81);
    assert_eq!(i50.len(), 97);

    let p720_100 = ff_generate_avci_extradata(1280, AvFieldOrder::Progressive).unwrap();
    let p720_50 = ff_generate_avci_extradata(960, AvFieldOrder::Progressive).unwrap();
    assert_eq!(p720_100.len(), 89);
    assert_eq!(p720_50.len(), 81);
    assert_ne!(p720_100, p720_50);

    assert!(ff_generate_avci_extradata(640, AvFieldOrder::Progressive).is_none());
}

#[test]
fn find_stream_index_by_id_works() {
    assert_eq!(ff_find_stream_index_by_id(&[10, 20, 30], 20), Some(1));
    assert_eq!(ff_find_stream_index_by_id(&[10, 20, 30], 99), None);
    assert_eq!(ff_find_stream_index_by_id(&[], 1), None);
}

#[test]
fn creation_time_metadata_roundtrip() {
    let mut meta: Option<AVDictionary> = None;
    // no metadata
    assert_eq!(ff_parse_creation_time_metadata(meta.as_ref(), false).unwrap(), None);
    assert_eq!(ff_standardize_creation_time(&mut meta).unwrap(), false);

    // set a parseable creation_time
    av_dict_set(&mut meta, Some("creation_time"), Some("2011-02-03T04:05:06Z"), 0);
    let ts = ff_parse_creation_time_metadata(meta.as_ref(), false).unwrap().unwrap();
    // 2011-02-03T04:05:06Z in microseconds
    // compute expected via our formatter roundtrip
    let changed = ff_standardize_creation_time(&mut meta).unwrap();
    assert!(changed);
    let v = av_dict_get(meta.as_ref(), "creation_time", None, AV_DICT_IGNORE_SUFFIX).unwrap();
    let s = v.value.as_deref().unwrap();
    assert!(s.starts_with("2011-02-03T04:05:06."));
    assert!(s.ends_with('Z'));
    // parse again
    let ts2 = ff_parse_creation_time_metadata(meta.as_ref(), false).unwrap().unwrap();
    assert_eq!(ts, ts2);
}
