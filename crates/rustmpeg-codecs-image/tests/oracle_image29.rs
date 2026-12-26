//! Oracle tests for image codec gaps (BMP 16-bit/bitfields decode, PCX decode smoke).
//! Uses system ffmpeg 9.1 on PATH as oracle.

use rustmpeg_codecs_image::bmp::decode_bmp;
use rustmpeg_util::pixfmt::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static CTR: AtomicUsize = AtomicUsize::new(0);

fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(format!("{name}.exe"));
        if cand.is_file() {
            if let Ok(out) = Command::new(&cand).arg("-version").output() {
                let mut s = String::new();
                s.push_str(&String::from_utf8_lossy(&out.stdout));
                s.push_str(&String::from_utf8_lossy(&out.stderr));
                if !s.to_lowercase().contains("rustmpeg") {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn tmpdir() -> PathBuf {
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("rustmpeg_img29_{}_{}", std::process::id(), n));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn run(cmd: &mut Command) -> bool {
    cmd.output().map(|o| o.status.success()).unwrap_or(false)
}

fn ffmpeg_decode_raw(ffmpeg: &Path, input: &Path, out: &Path, pix_fmt: &str) -> bool {
    run(Command::new(ffmpeg)
        .args(["-y", "-loglevel", "error", "-i"]).arg(input)
        .args(["-frames:v", "1", "-pix_fmt", pix_fmt, "-f", "rawvideo"]).arg(out))
}

fn tight(frame: &rustmpeg_util::AVFrame, row_bytes: usize) -> Vec<u8> {
    let h = frame.height as usize;
    let ls = frame.linesize[0] as usize;
    let data = frame.data[0].as_ref().unwrap().as_slice();
    let mut out = Vec::with_capacity(h * row_bytes);
    for y in 0..h {
        out.extend_from_slice(&data[y * ls..y * ls + row_bytes]);
    }
    out
}

#[test]
fn oracle_bmp_decode_rgb565_bitfields() {
    let Some(ffmpeg) = find_tool("ffmpeg") else { eprintln!("skip: no system ffmpeg"); return; };
    let dir = tmpdir();
    let src = dir.join("src.rgb565le");
    let (w, h) = (7u32, 5u32);
    let mut raw = Vec::new();
    for y in 0..h { for x in 0..w { let px: u16 = (((x & 0x1f) as u16) << 11) | (((y & 0x3f) as u16) << 5) | (((x + y) & 0x1f) as u16); raw.extend_from_slice(&px.to_le_bytes()); } }
    fs::write(&src, &raw).unwrap();
    let bmp = dir.join("t.bmp");
    let ok = run(Command::new(&ffmpeg).args(["-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb565le","-s",&format!("{w}x{h}"),"-i"]).arg(&src).args(["-frames:v","1"]).arg(&bmp));
    if !ok { eprintln!("skip: ffmpeg could not produce rgb565 bmp"); let _ = fs::remove_dir_all(&dir); return; }
    let ours = decode_bmp(&fs::read(&bmp).unwrap()).expect("decode bmp");
    assert_eq!(ours.width, w as i32);
    assert_eq!(ours.height, h as i32);
    assert_eq!(ours.format, AV_PIX_FMT_RGB565LE);
    let out = dir.join("ref.rgb565le");
    assert!(ffmpeg_decode_raw(&ffmpeg, &bmp, &out, "rgb565le"));
    assert_eq!(tight(&ours, (w as usize) * 2), fs::read(&out).unwrap());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn oracle_bmp_decode_rgb555_bi_rgb() {
    let Some(ffmpeg) = find_tool("ffmpeg") else { eprintln!("skip: no system ffmpeg"); return; };
    let dir = tmpdir();
    let src = dir.join("src.rgb555le");
    let (w, h) = (9u32, 4u32);
    let mut raw = Vec::new();
    for y in 0..h { for x in 0..w { let px: u16 = (((x & 0x1f) as u16) << 10) | (((y & 0x1f) as u16) << 5) | (((x + y) & 0x1f) as u16); raw.extend_from_slice(&px.to_le_bytes()); } }
    fs::write(&src, &raw).unwrap();
    let bmp = dir.join("t.bmp");
    let ok = run(Command::new(&ffmpeg).args(["-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb555le","-s",&format!("{w}x{h}"),"-i"]).arg(&src).args(["-frames:v","1"]).arg(&bmp));
    if !ok { eprintln!("skip: ffmpeg could not produce rgb555 bmp"); let _ = fs::remove_dir_all(&dir); return; }
    let ours = decode_bmp(&fs::read(&bmp).unwrap()).expect("decode bmp");
    assert_eq!(ours.format, AV_PIX_FMT_RGB555LE);
    let out = dir.join("ref.rgb555le");
    assert!(ffmpeg_decode_raw(&ffmpeg, &bmp, &out, "rgb555le"));
    assert_eq!(tight(&ours, (w as usize) * 2), fs::read(&out).unwrap());
    let _ = fs::remove_dir_all(&dir);
}
