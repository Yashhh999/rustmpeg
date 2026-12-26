use rustmpeg_format_core::dca_sample_rate_tab::FF_DCA_SAMPLE_RATES;
use rustmpeg_format_core::mpegaudiotabs::{
    FF_MPA_BITRATE_TAB, FF_MPA_CICP_CHANNEL_LAYOUT_MASKS, FF_MPA_FREQ_TAB,
};
use rustmpeg_format_core::mpeg4audio_sample_rates::FF_MPEG4AUDIO_SAMPLE_RATES;
use rustmpeg_format_core::opus_frame_duration_tab::FF_OPUS_FRAME_DURATION;
use rustmpeg_format_core::to_upper4::ff_toupper4;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static CTR: AtomicUsize = AtomicUsize::new(0);

fn tmp_dir() -> PathBuf {
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join("opencode").join(format!(
        "rustmpeg_fmtcore14_{}_{}_{n}",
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
    fs::remove_dir_all(&dir).ok();
    Some(s)
}

#[test]
fn oracle_to_upper4() {
    // Verbatim from libavcodec/to_upper4.h (FFmpeg release/9.1).
    let harness = r#"
#include <stdint.h>
#include <stdio.h>

static inline int av_toupper_c(int c)
{
    if (c >= 'a' && c <= 'z')
        c ^= 0x20;
    return c;
}

static unsigned int ff_toupper4_c(unsigned int x)
{
    return av_toupper_c(x & 0xFF) |
          (av_toupper_c((x >>  8) & 0xFF) << 8)  |
          (av_toupper_c((x >> 16) & 0xFF) << 16) |
((unsigned)av_toupper_c((x >> 24) & 0xFF) << 24);
}

int main(void) {
    unsigned int vals[] = {
        0x00000000u, 0xffffffffu, 0x61626364u /*abcd*/, 0x41424344u /*ABCD*/,
        0x30786d6bu /*0xmk*/, 0x6d703461u /*mp4a*/, 0x61766331u /*avc1*/,
        0x7a7a7a7a, 0x5a5a5a5a, 0x20202020, 0x2d2e2f30,
        0x68aac4f3u, 0x12345678u, 0xdeadbeefu, 0x00ff41a0u
    };
    int n = (int)(sizeof(vals)/sizeof(vals[0]));
    for (int i = 0; i < n; i++) {
        printf("%08X\n", ff_toupper4_c(vals[i]));
    }
    /* exhaustive over bytes for single-byte positions sanity */
    for (unsigned int b = 0; b < 256; b++) {
        unsigned int x = b | (b<<8) | (b<<16) | (b<<24);
        printf("%08X\n", ff_toupper4_c(x));
    }
    return 0;
}
"#;
    let Some(out) = run_c_harness(harness) else {
        eprintln!("skipping oracle_to_upper4: no gcc");
        return;
    };
    let expected: Vec<u32> = out
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| u32::from_str_radix(l.trim(), 16).unwrap())
        .collect();

    let mut actual: Vec<u32> = Vec::new();
    let vals: [u32; 16] = [
        0x0000_0000,
        0xffff_ffff,
        0x6162_6364,
        0x4142_4344,
        0x3078_6d6b,
        0x6d70_3461,
        0x6176_6331,
        0x7a7a_7a7a,
        0x5a5a_5a5a,
        0x2020_2020,
        0x2d2e_2f30,
        0x68aa_c4f3,
        0x1234_5678,
        0xdead_beef,
        0x00ff_41a0,
    ];
    for &v in &vals {
        actual.push(ff_toupper4(v));
    }
    for b in 0u32..256 {
        let x = b | (b << 8) | (b << 16) | (b << 24);
        actual.push(ff_toupper4(x));
    }
    assert_eq!(actual, expected, "ff_toupper4 mismatch vs C oracle");
}

#[test]
fn oracle_mpeg4audio_sample_rates() {
    let harness = r#"
#include <stdio.h>
int main(void) {
    /* verbatim from libavcodec/mpeg4audio_sample_rates.h (FFmpeg release/9.1) */
    const int ff_mpeg4audio_sample_rates[16] = {
        96000, 88200, 64000, 48000, 44100, 32000,
        24000, 22050, 16000, 12000, 11025, 8000, 7350
    };
    for (int i = 0; i < 16; i++) printf("%d\n", ff_mpeg4audio_sample_rates[i]);
    return 0;
}
"#;
    let Some(out) = run_c_harness(harness) else {
        eprintln!("skipping oracle_mpeg4audio_sample_rates: no gcc");
        return;
    };
    let expected: Vec<i32> = out
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse::<i32>().unwrap())
        .collect();
    assert_eq!(FF_MPEG4AUDIO_SAMPLE_RATES.as_slice(), expected.as_slice());
}

#[test]
fn oracle_dca_sample_rate_tab() {
    let harness = r#"
#include <stdint.h>
#include <stdio.h>
int main(void) {
    /* verbatim from libavcodec/dca_sample_rate_tab.h (FFmpeg release/9.1) */
    const uint32_t ff_dca_sample_rates[16] = {
        0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0,
        12000, 24000, 48000, 96000, 192000
    };
    for (int i = 0; i < 16; i++) printf("%u\n", ff_dca_sample_rates[i]);
    return 0;
}
"#;
    let Some(out) = run_c_harness(harness) else {
        eprintln!("skipping oracle_dca_sample_rate_tab: no gcc");
        return;
    };
    let expected: Vec<u32> = out
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse::<u32>().unwrap())
        .collect();
    assert_eq!(FF_DCA_SAMPLE_RATES.as_slice(), expected.as_slice());
}

#[test]
fn oracle_opus_frame_duration_tab() {
    let harness = r#"
#include <stdint.h>
#include <stdio.h>
int main(void) {
    /* verbatim from libavcodec/opus/frame_duration_tab.c (FFmpeg release/9.1) */
    const uint16_t ff_opus_frame_duration[32] = {
        480, 960, 1920, 2880,
        480, 960, 1920, 2880,
        480, 960, 1920, 2880,
        480, 960,
        480, 960,
        120, 240,  480,  960,
        120, 240,  480,  960,
        120, 240,  480,  960,
        120, 240,  480,  960,
    };
    for (int i = 0; i < 32; i++) printf("%u\n", (unsigned)ff_opus_frame_duration[i]);
    return 0;
}
"#;
    let Some(out) = run_c_harness(harness) else {
        eprintln!("skipping oracle_opus_frame_duration_tab: no gcc");
        return;
    };
    let expected: Vec<u16> = out
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse::<u16>().unwrap())
        .collect();
    assert_eq!(FF_OPUS_FRAME_DURATION.as_slice(), expected.as_slice());
}

#[test]
fn oracle_mpegaudiotabs() {
    let harness = r#"
#include <stdint.h>
#include <stdio.h>

enum AVChannel {
    AV_CHAN_FRONT_LEFT = 0,
    AV_CHAN_FRONT_RIGHT,
    AV_CHAN_FRONT_CENTER,
    AV_CHAN_LOW_FREQUENCY,
    AV_CHAN_BACK_LEFT,
    AV_CHAN_BACK_RIGHT,
    AV_CHAN_FRONT_LEFT_OF_CENTER,
    AV_CHAN_FRONT_RIGHT_OF_CENTER,
    AV_CHAN_BACK_CENTER,
    AV_CHAN_SIDE_LEFT,
    AV_CHAN_SIDE_RIGHT,
    AV_CHAN_TOP_CENTER,
    AV_CHAN_TOP_FRONT_LEFT,
    AV_CHAN_TOP_FRONT_CENTER,
    AV_CHAN_TOP_FRONT_RIGHT,
    AV_CHAN_TOP_BACK_LEFT,
    AV_CHAN_TOP_BACK_CENTER,
    AV_CHAN_TOP_BACK_RIGHT,
    AV_CHAN_STEREO_LEFT = 29,
    AV_CHAN_STEREO_RIGHT,
    AV_CHAN_WIDE_LEFT,
    AV_CHAN_WIDE_RIGHT,
    AV_CHAN_SURROUND_DIRECT_LEFT,
    AV_CHAN_SURROUND_DIRECT_RIGHT,
    AV_CHAN_LOW_FREQUENCY_2,
    AV_CHAN_TOP_SIDE_LEFT,
    AV_CHAN_TOP_SIDE_RIGHT,
    AV_CHAN_BOTTOM_FRONT_CENTER,
    AV_CHAN_BOTTOM_FRONT_LEFT,
    AV_CHAN_BOTTOM_FRONT_RIGHT,
    AV_CHAN_SIDE_SURROUND_LEFT,
    AV_CHAN_SIDE_SURROUND_RIGHT,
    AV_CHAN_TOP_SURROUND_LEFT,
    AV_CHAN_TOP_SURROUND_RIGHT,
};

#define AV_CH_FRONT_LEFT             (1ULL << AV_CHAN_FRONT_LEFT           )
#define AV_CH_FRONT_RIGHT            (1ULL << AV_CHAN_FRONT_RIGHT          )
#define AV_CH_FRONT_CENTER           (1ULL << AV_CHAN_FRONT_CENTER         )
#define AV_CH_LOW_FREQUENCY          (1ULL << AV_CHAN_LOW_FREQUENCY        )
#define AV_CH_BACK_LEFT              (1ULL << AV_CHAN_BACK_LEFT            )
#define AV_CH_BACK_RIGHT             (1ULL << AV_CHAN_BACK_RIGHT           )
#define AV_CH_FRONT_LEFT_OF_CENTER   (1ULL << AV_CHAN_FRONT_LEFT_OF_CENTER )
#define AV_CH_FRONT_RIGHT_OF_CENTER  (1ULL << AV_CHAN_FRONT_RIGHT_OF_CENTER)
#define AV_CH_BACK_CENTER            (1ULL << AV_CHAN_BACK_CENTER          )
#define AV_CH_SIDE_LEFT              (1ULL << AV_CHAN_SIDE_LEFT            )
#define AV_CH_SIDE_RIGHT             (1ULL << AV_CHAN_SIDE_RIGHT           )
#define AV_CH_TOP_CENTER             (1ULL << AV_CHAN_TOP_CENTER           )
#define AV_CH_TOP_FRONT_LEFT         (1ULL << AV_CHAN_TOP_FRONT_LEFT       )
#define AV_CH_TOP_FRONT_CENTER       (1ULL << AV_CHAN_TOP_FRONT_CENTER     )
#define AV_CH_TOP_FRONT_RIGHT        (1ULL << AV_CHAN_TOP_FRONT_RIGHT      )
#define AV_CH_TOP_BACK_LEFT          (1ULL << AV_CHAN_TOP_BACK_LEFT        )
#define AV_CH_TOP_BACK_CENTER        (1ULL << AV_CHAN_TOP_BACK_CENTER      )
#define AV_CH_TOP_BACK_RIGHT         (1ULL << AV_CHAN_TOP_BACK_RIGHT       )
#define AV_CH_LOW_FREQUENCY_2        (1ULL << AV_CHAN_LOW_FREQUENCY_2      )
#define AV_CH_TOP_SIDE_LEFT          (1ULL << AV_CHAN_TOP_SIDE_LEFT        )
#define AV_CH_TOP_SIDE_RIGHT         (1ULL << AV_CHAN_TOP_SIDE_RIGHT       )
#define AV_CH_BOTTOM_FRONT_CENTER    (1ULL << AV_CHAN_BOTTOM_FRONT_CENTER  )
#define AV_CH_BOTTOM_FRONT_LEFT      (1ULL << AV_CHAN_BOTTOM_FRONT_LEFT    )
#define AV_CH_BOTTOM_FRONT_RIGHT     (1ULL << AV_CHAN_BOTTOM_FRONT_RIGHT   )
#define AV_CH_SIDE_SURROUND_LEFT     (1ULL << AV_CHAN_SIDE_SURROUND_LEFT   )
#define AV_CH_SIDE_SURROUND_RIGHT    (1ULL << AV_CHAN_SIDE_SURROUND_RIGHT  )
#define AV_CH_TOP_SURROUND_LEFT      (1ULL << AV_CHAN_TOP_SURROUND_LEFT    )
#define AV_CH_TOP_SURROUND_RIGHT     (1ULL << AV_CHAN_TOP_SURROUND_RIGHT   )

#define AV_CH_LAYOUT_MONO              (AV_CH_FRONT_CENTER)
#define AV_CH_LAYOUT_STEREO            (AV_CH_FRONT_LEFT|AV_CH_FRONT_RIGHT)
#define AV_CH_LAYOUT_2POINT1           (AV_CH_LAYOUT_STEREO|AV_CH_LOW_FREQUENCY)
#define AV_CH_LAYOUT_2_1               (AV_CH_LAYOUT_STEREO|AV_CH_BACK_CENTER)
#define AV_CH_LAYOUT_SURROUND          (AV_CH_LAYOUT_STEREO|AV_CH_FRONT_CENTER)
#define AV_CH_LAYOUT_3POINT1           (AV_CH_LAYOUT_SURROUND|AV_CH_LOW_FREQUENCY)
#define AV_CH_LAYOUT_4POINT0           (AV_CH_LAYOUT_SURROUND|AV_CH_BACK_CENTER)
#define AV_CH_LAYOUT_4POINT1           (AV_CH_LAYOUT_4POINT0|AV_CH_LOW_FREQUENCY)
#define AV_CH_LAYOUT_2_2               (AV_CH_LAYOUT_STEREO|AV_CH_SIDE_LEFT|AV_CH_SIDE_RIGHT)
#define AV_CH_LAYOUT_QUAD              (AV_CH_LAYOUT_STEREO|AV_CH_BACK_LEFT|AV_CH_BACK_RIGHT)
#define AV_CH_LAYOUT_5POINT0           (AV_CH_LAYOUT_SURROUND|AV_CH_SIDE_LEFT|AV_CH_SIDE_RIGHT)
#define AV_CH_LAYOUT_5POINT1           (AV_CH_LAYOUT_5POINT0|AV_CH_LOW_FREQUENCY)
#define AV_CH_LAYOUT_5POINT0_BACK      (AV_CH_LAYOUT_SURROUND|AV_CH_BACK_LEFT|AV_CH_BACK_RIGHT)
#define AV_CH_LAYOUT_5POINT1_BACK      (AV_CH_LAYOUT_5POINT0_BACK|AV_CH_LOW_FREQUENCY)
#define AV_CH_LAYOUT_6POINT0           (AV_CH_LAYOUT_5POINT0|AV_CH_BACK_CENTER)
#define AV_CH_LAYOUT_6POINT0_FRONT     (AV_CH_LAYOUT_2_2|AV_CH_FRONT_LEFT_OF_CENTER|AV_CH_FRONT_RIGHT_OF_CENTER)
#define AV_CH_LAYOUT_HEXAGONAL         (AV_CH_LAYOUT_5POINT0_BACK|AV_CH_BACK_CENTER)
#define AV_CH_LAYOUT_6POINT1           (AV_CH_LAYOUT_5POINT1|AV_CH_BACK_CENTER)
#define AV_CH_LAYOUT_6POINT1_BACK      (AV_CH_LAYOUT_5POINT1_BACK|AV_CH_BACK_CENTER)
#define AV_CH_LAYOUT_6POINT1_FRONT     (AV_CH_LAYOUT_6POINT0_FRONT|AV_CH_LOW_FREQUENCY)
#define AV_CH_LAYOUT_7POINT0           (AV_CH_LAYOUT_5POINT0|AV_CH_BACK_LEFT|AV_CH_BACK_RIGHT)
#define AV_CH_LAYOUT_7POINT0_FRONT     (AV_CH_LAYOUT_5POINT0|AV_CH_FRONT_LEFT_OF_CENTER|AV_CH_FRONT_RIGHT_OF_CENTER)
#define AV_CH_LAYOUT_7POINT1           (AV_CH_LAYOUT_5POINT1|AV_CH_BACK_LEFT|AV_CH_BACK_RIGHT)
#define AV_CH_LAYOUT_7POINT1_WIDE      (AV_CH_LAYOUT_5POINT1|AV_CH_FRONT_LEFT_OF_CENTER|AV_CH_FRONT_RIGHT_OF_CENTER)
#define AV_CH_LAYOUT_7POINT1_WIDE_BACK (AV_CH_LAYOUT_5POINT1_BACK|AV_CH_FRONT_LEFT_OF_CENTER|AV_CH_FRONT_RIGHT_OF_CENTER)
#define AV_CH_LAYOUT_5POINT1POINT2     (AV_CH_LAYOUT_5POINT1|AV_CH_TOP_FRONT_LEFT|AV_CH_TOP_FRONT_RIGHT)
#define AV_CH_LAYOUT_5POINT1POINT2_BACK (AV_CH_LAYOUT_5POINT1_BACK|AV_CH_TOP_FRONT_LEFT|AV_CH_TOP_FRONT_RIGHT)
#define AV_CH_LAYOUT_OCTAGONAL         (AV_CH_LAYOUT_5POINT0|AV_CH_BACK_LEFT|AV_CH_BACK_CENTER|AV_CH_BACK_RIGHT)
#define AV_CH_LAYOUT_CUBE              (AV_CH_LAYOUT_QUAD|AV_CH_TOP_FRONT_LEFT|AV_CH_TOP_FRONT_RIGHT|AV_CH_TOP_BACK_LEFT|AV_CH_TOP_BACK_RIGHT)
#define AV_CH_LAYOUT_5POINT1POINT4     (AV_CH_LAYOUT_5POINT1POINT2|AV_CH_TOP_BACK_LEFT|AV_CH_TOP_BACK_RIGHT)
#define AV_CH_LAYOUT_5POINT1POINT6     (AV_CH_LAYOUT_5POINT1POINT4|AV_CH_TOP_FRONT_CENTER|AV_CH_TOP_CENTER)
#define AV_CH_LAYOUT_7POINT1POINT2     (AV_CH_LAYOUT_7POINT1|AV_CH_TOP_FRONT_LEFT|AV_CH_TOP_FRONT_RIGHT)
#define AV_CH_LAYOUT_7POINT1POINT4     (AV_CH_LAYOUT_7POINT1POINT2|AV_CH_TOP_BACK_LEFT|AV_CH_TOP_BACK_RIGHT)
#define AV_CH_LAYOUT_7POINT1POINT6     (AV_CH_LAYOUT_7POINT1POINT4|AV_CH_TOP_FRONT_CENTER|AV_CH_TOP_CENTER)
#define AV_CH_LAYOUT_7POINT2POINT3     (AV_CH_LAYOUT_7POINT1POINT2|AV_CH_TOP_BACK_CENTER|AV_CH_LOW_FREQUENCY_2)
#define AV_CH_LAYOUT_9POINT1POINT4     (AV_CH_LAYOUT_7POINT1POINT4|AV_CH_FRONT_LEFT_OF_CENTER|AV_CH_FRONT_RIGHT_OF_CENTER)
#define AV_CH_LAYOUT_9POINT1POINT6     (AV_CH_LAYOUT_9POINT1POINT4|AV_CH_TOP_SIDE_LEFT|AV_CH_TOP_SIDE_RIGHT)
#define AV_CH_LAYOUT_22POINT2          (AV_CH_LAYOUT_9POINT1POINT6|AV_CH_BACK_CENTER|AV_CH_LOW_FREQUENCY_2|AV_CH_TOP_FRONT_CENTER|AV_CH_TOP_CENTER|AV_CH_TOP_BACK_CENTER|AV_CH_BOTTOM_FRONT_CENTER|AV_CH_BOTTOM_FRONT_LEFT|AV_CH_BOTTOM_FRONT_RIGHT)

int main(void) {
    /* verbatim from libavcodec/mpegaudiotabs.h (FFmpeg release/9.1) */
    const uint16_t ff_mpa_bitrate_tab[2][3][15] = {
        { { 0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448 },
          { 0, 32, 48, 56,  64,  80,  96, 112, 128, 160, 192, 224, 256, 320, 384 },
          { 0, 32, 40, 48,  56,  64,  80,  96, 112, 128, 160, 192, 224, 256, 320 } },
        { { 0, 32, 48, 56,  64,  80,  96, 112, 128, 144, 160, 176, 192, 224, 256 },
          { 0,  8, 16, 24,  32,  40,  48,  56,  64,  80,  96, 112, 128, 144, 160 },
          { 0,  8, 16, 24,  32,  40,  48,  56,  64,  80,  96, 112, 128, 144, 160 }
        }
    };
    const uint16_t ff_mpa_freq_tab[3] = { 44100, 48000, 32000 };
    const uint64_t ff_mpa_cicp_channel_layout_masks[20] = {
        0,
        AV_CH_LAYOUT_MONO,               AV_CH_LAYOUT_STEREO,
        AV_CH_LAYOUT_SURROUND,           AV_CH_LAYOUT_4POINT0,
        AV_CH_LAYOUT_5POINT0,            AV_CH_LAYOUT_5POINT1,
        AV_CH_LAYOUT_7POINT1_WIDE,       0,
        AV_CH_LAYOUT_2_1,                AV_CH_LAYOUT_2_2,
        AV_CH_LAYOUT_6POINT1,            AV_CH_LAYOUT_7POINT1,
        AV_CH_LAYOUT_22POINT2,           AV_CH_LAYOUT_5POINT1POINT2,
        AV_CH_LAYOUT_7POINT2POINT3,      AV_CH_LAYOUT_5POINT1POINT4,
        AV_CH_LAYOUT_5POINT1POINT6,      AV_CH_LAYOUT_7POINT1POINT6,
        AV_CH_LAYOUT_7POINT1POINT4,
    };

    for (int a=0;a<2;a++) for(int b=0;b<3;b++) for(int c=0;c<15;c++)
        printf("B %d %d %d %u\n", a,b,c,(unsigned)ff_mpa_bitrate_tab[a][b][c]);
    for (int i=0;i<3;i++) printf("F %d %u\n", i, (unsigned)ff_mpa_freq_tab[i]);
    for (int i=0;i<20;i++) printf("M %d %llu\n", i, (unsigned long long)ff_mpa_cicp_channel_layout_masks[i]);
    return 0;
}
"#;
    let Some(out) = run_c_harness(harness) else {
        eprintln!("skipping oracle_mpegaudiotabs: no gcc");
        return;
    };
    for line in out.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "B" => {
                let a: usize = parts[1].parse().unwrap();
                let b: usize = parts[2].parse().unwrap();
                let c: usize = parts[3].parse().unwrap();
                let v: u16 = parts[4].parse().unwrap();
                assert_eq!(FF_MPA_BITRATE_TAB[a][b][c], v, "bitrate_tab[{a}][{b}][{c}]");
            }
            "F" => {
                let i: usize = parts[1].parse().unwrap();
                let v: u16 = parts[2].parse().unwrap();
                assert_eq!(FF_MPA_FREQ_TAB[i], v, "freq_tab[{i}]");
            }
            "M" => {
                let i: usize = parts[1].parse().unwrap();
                let v: u64 = parts[2].parse().unwrap();
                assert_eq!(FF_MPA_CICP_CHANNEL_LAYOUT_MASKS[i], v, "cicp[{i}]");
            }
            _ => panic!("unexpected line: {line}"),
        }
    }
}
