//! Oracle tests for the RV30/RV40 decoder (`rustmpeg_codecs_video::rv34`).
//!
//! Fixtures are minimal hand-crafted RealVideo I-frames (single / 2x2
//! macroblocks, I16x16 DC prediction, CBP=0, all-zero DC block) produced by
//! `rv34enc.py`. The reference YUV420P output of each packet was generated
//! once with the system **FFmpeg 9.1** oracle (`ffmpeg -cpuflags 0 -c:v
//! rv30/rv40 -i <avi> -f rawvideo -pix_fmt yuv420p`), so the expected bytes
//! below are the upstream C decoder's bit-exact output. The tests decode the
//! same packet with the Rust port and compare every plane byte.
//!
//! The crafted frames are uniform gray (128): the first MB has no neighbours
//! so intra 16x16 prediction selects DC_128, and the zero DC block adds 0.
//! This exercises the slice header, MB header, CBP/first-pattern VLC, the
//! 16x16 DC transform, intra prediction, chroma prediction and the frame
//! output path (including the low-delay B-frame reordering flush).

use rustmpeg_codecs_video::rv34::Rv34Decoder;

fn hex(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Walk PATH for a real ffmpeg/ffprobe, skipping any binary whose `-version`
/// mentions "rustmpeg" (the in-tree build). Returns the path if found.
fn find_oracle_ffmpeg() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let p = dir.join(name);
            if p.is_file() {
                if let Ok(out) = std::process::Command::new(&p).arg("-version").output() {
                    let s = String::from_utf8_lossy(&out.stdout);
                    if !s.contains("rustmpeg") {
                        return Some(p);
                    }
                }
            }
        }
    }
    None
}

fn decode_frame(pkt: &[u8], w: i32, h: i32, rv30: bool, extradata: &[u8]) -> Vec<Vec<u8>> {
    let mut dec = if rv30 { Rv34Decoder::new_rv30() } else { Rv34Decoder::new_rv40() };
    dec.open(w, h, extradata).unwrap_or_else(|e| panic!("open failed {e}"));
    // First I-frame is delayed (low-delay reordering); the flush emits it.
    let _ = dec.decode_packet(pkt).unwrap_or_else(|e| panic!("decode failed {e}"));
    let f = dec.flush().unwrap_or_else(|e| panic!("flush failed {e}")).expect("frame");
    assert_eq!(f.width, w);
    assert_eq!(f.height, h);
    f.data.to_vec()
}

fn check_case(name: &str, pkt_hex: &str, ref_hex: &str, w: i32, h: i32, rv30: bool, extradata: &[u8]) {
    let pkt = hex(pkt_hex);
    let expect = hex(ref_hex);
    let planes = decode_frame(&pkt, w, h, rv30, extradata);
    let mut got = Vec::new();
    for p in &planes {
        got.extend_from_slice(p);
    }
    assert_eq!(got.len(), expect.len(), "{name}: output size");
    let mut first_diff = None;
    for (i, (a, b)) in got.iter().zip(expect.iter()).enumerate() {
        if a != b {
            first_diff = Some((i, *a, *b));
            break;
        }
    }
    assert!(first_diff.is_none(), "{name}: first diff {:?} (got {} bytes, want {} bytes)", first_diff, got.len(), expect.len());
}

#[test]
fn test_rv30_16x16() {
    const PKT: &str = "0001000000000000000000000040";
    const REF: &str = "808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080";
    check_case("rv30_16x16", PKT, REF, 16, 16, true, &[0x00, 0x00]);
}
#[test]
fn test_rv30_32x32() {
    const PKT: &str = "0001000000000000000000000040810200";
    const REF: &str = "808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080";
    check_case("rv30_32x32", PKT, REF, 32, 32, true, &[0x00, 0x00]);
}
#[test]
fn test_rv40_16x16() {
    const PKT: &str = "0001000000000000000000003827820100";
    const REF: &str = "808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080";
    check_case("rv40_16x16", PKT, REF, 16, 16, false, &[]);
}
#[test]
fn test_rv40_32x32() {
    const PKT: &str = "0001000000000000000000003847840102040800";
    const REF: &str = "808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080";
    check_case("rv40_32x32", PKT, REF, 32, 32, false, &[]);
}

/// RV30 I+P sequence: the P-frame (P_16x16, MV=0, CBP=0) is a copy of the
/// I-frame. Exercises the inter macroblock path, interleaved SE-golomb motion
/// vectors, motion compensation and the low-delay reference rotation.
#[test]
fn test_rv30_ip_sequence() {
    const I_PKT: &str = "0001000000000000000000000040";
    const P_PKT: &str = "000100000000000000100000002d80";
    let i_pkt = hex(I_PKT);
    let p_pkt = hex(P_PKT);
    let mut dec = Rv34Decoder::new_rv30();
    dec.open(16, 16, &[0x00, 0x00]).unwrap();
    // I-frame is delayed (no output yet).
    assert!(dec.decode_packet(&i_pkt).unwrap().is_none());
    // P-frame outputs the I-frame (last_pic).
    let f_i = dec.decode_packet(&p_pkt).unwrap().expect("I-frame");
    assert_eq!(f_i.width, 16);
    for p in &f_i.data { for &px in p { assert_eq!(px, 128, "I-frame not gray"); } }
    // Flush outputs the P-frame (next_pic).
    let f_p = dec.flush().unwrap().expect("P-frame");
    assert_eq!(f_p.width, 16);
    for p in &f_p.data { for &px in p { assert_eq!(px, 128, "P-frame not gray"); } }
}

/// Minimal AVI muxer (only used by the live oracle test to feed raw packets
/// to the system ffmpeg). Mirrors the Python `avimux.py` used to create the
/// embedded fixtures.
mod avimux {
    fn fourcc(s: &str) -> &[u8] { s.as_bytes() }
    fn chunk(fcc: &[u8], data: &[u8]) -> Vec<u8> {
        let mut v = fcc.to_vec();
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(data);
        v
    }
    fn list_chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
        let mut v = b"LIST".to_vec();
        v.extend_from_slice(&((data.len() + 4) as u32).to_le_bytes());
        v.extend_from_slice(kind);
        v.extend_from_slice(data);
        v
    }
    fn pad4(d: &[u8]) -> Vec<u8> { let mut v = d.to_vec(); if v.len() % 2 == 1 { v.push(0); } v }
    pub fn mux_avi(packets: &[&[u8]], width: i32, height: i32, handler: &str, extradata: &[u8]) -> Vec<u8> {
        let n = packets.len();
        let avih = {
            let mut v = Vec::new();
            v.extend_from_slice(&40000u32.to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&0x10u32.to_le_bytes());
            v.extend_from_slice(&(n as u32).to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&(width as u32).to_le_bytes());
            v.extend_from_slice(&(height as u32).to_le_bytes());
            v.extend_from_slice(&[0u8; 16]);
            v
        };
        let strh = {
            let mut v = Vec::new();
            v.extend_from_slice(b"vids");
            v.extend_from_slice(fourcc(handler));
            v.extend_from_slice(&[0u8; 4]); // flags
            v.extend_from_slice(&[0u8; 4]); // priority+language
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&25u32.to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&(n as u32).to_le_bytes());
            v.extend_from_slice(&((width * height * 3 / 2) as u32).to_le_bytes());
            v.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            v.extend_from_slice(&0i16.to_le_bytes());
            v.extend_from_slice(&0i16.to_le_bytes());
            v.extend_from_slice(&(width as i16).to_le_bytes());
            v.extend_from_slice(&(height as i16).to_le_bytes());
            v
        };
        let mut strf = Vec::new();
        strf.extend_from_slice(&((40 + extradata.len()) as u32).to_le_bytes());
        strf.extend_from_slice(&(width as i32).to_le_bytes());
        strf.extend_from_slice(&(height as i32).to_le_bytes());
        strf.extend_from_slice(&1u16.to_le_bytes());
        strf.extend_from_slice(&24u16.to_le_bytes());
        strf.extend_from_slice(fourcc(handler));
        strf.extend_from_slice(&((width * height * 3 / 2) as u32).to_le_bytes());
        strf.extend_from_slice(&[0u8; 16]);
        strf.extend_from_slice(extradata);
        let hdrl = list_chunk(b"hdrl", &{
            let mut v = chunk(b"avih", &avih);
            v.extend_from_slice(&list_chunk(b"strl", &{
                let mut s = chunk(b"strh", &strh);
                s.extend_from_slice(&chunk(b"strf", &strf));
                s
            }));
            v
        });
        let mut movi_data = Vec::new();
        for p in packets {
            movi_data.extend_from_slice(&pad4(&chunk(b"00dc", p)));
        }
        let movi = list_chunk(b"movi", &movi_data);
        let mut body = b"AVI ".to_vec();
        body.extend_from_slice(&hdrl);
        body.extend_from_slice(&movi);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }
}

/// Live differential check against the system FFmpeg 9.1 (skipped when no
/// real ffmpeg is on PATH). Decodes each crafted packet with both the oracle
/// and the Rust port and compares the raw YUV420P planes byte-for-byte.
#[test]
fn test_live_ffmpeg_oracle() {
    let Some(ff) = find_oracle_ffmpeg() else {
        eprintln!("oracle ffmpeg not found on PATH; skipping live check");
        return;
    };
    let tmp = std::env::temp_dir().join("rustmpeg_rv34_oracle");
    std::fs::create_dir_all(&tmp).unwrap();
    {
        const PKT: &str = "0001000000000000000000000040";
        let pkt = hex(PKT);
        let avi = avimux::mux_avi(&[pkt.as_slice()], 16, 16, "RV30", &[0x00, 0x00]);
        let avif = tmp.join("rv30_16x16.avi");
        let yuvf = tmp.join("rv30_16x16_live.yuv");
        std::fs::write(&avif, &avi).unwrap();
        let out = std::process::Command::new(&ff)
            .args(["-y", "-hide_banner", "-loglevel", "error", "-cpuflags", "0", "-c:v", "rv30", "-i"])
            .arg(&avif)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuvf)
            .output()
            .unwrap();
        assert!(out.status.success(), "rv30_16x16: ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
        let oracle = std::fs::read(&yuvf).unwrap();
        let planes = decode_frame(&pkt, 16, 16, true, &[0x00, 0x00]);
        let mut got = Vec::new();
        for p in &planes { got.extend_from_slice(p); }
        assert_eq!(got, oracle, "rv30_16x16: rust port differs from live ffmpeg");
    }
    {
        const PKT: &str = "0001000000000000000000000040810200";
        let pkt = hex(PKT);
        let avi = avimux::mux_avi(&[pkt.as_slice()], 32, 32, "RV30", &[0x00, 0x00]);
        let avif = tmp.join("rv30_32x32.avi");
        let yuvf = tmp.join("rv30_32x32_live.yuv");
        std::fs::write(&avif, &avi).unwrap();
        let out = std::process::Command::new(&ff)
            .args(["-y", "-hide_banner", "-loglevel", "error", "-cpuflags", "0", "-c:v", "rv30", "-i"])
            .arg(&avif)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuvf)
            .output()
            .unwrap();
        assert!(out.status.success(), "rv30_32x32: ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
        let oracle = std::fs::read(&yuvf).unwrap();
        let planes = decode_frame(&pkt, 32, 32, true, &[0x00, 0x00]);
        let mut got = Vec::new();
        for p in &planes { got.extend_from_slice(p); }
        assert_eq!(got, oracle, "rv30_32x32: rust port differs from live ffmpeg");
    }
    {
        const PKT: &str = "0001000000000000000000003827820100";
        let pkt = hex(PKT);
        let avi = avimux::mux_avi(&[pkt.as_slice()], 16, 16, "RV40", &[]);
        let avif = tmp.join("rv40_16x16.avi");
        let yuvf = tmp.join("rv40_16x16_live.yuv");
        std::fs::write(&avif, &avi).unwrap();
        let out = std::process::Command::new(&ff)
            .args(["-y", "-hide_banner", "-loglevel", "error", "-cpuflags", "0", "-c:v", "rv40", "-i"])
            .arg(&avif)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuvf)
            .output()
            .unwrap();
        assert!(out.status.success(), "rv40_16x16: ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
        let oracle = std::fs::read(&yuvf).unwrap();
        let planes = decode_frame(&pkt, 16, 16, false, &[]);
        let mut got = Vec::new();
        for p in &planes { got.extend_from_slice(p); }
        assert_eq!(got, oracle, "rv40_16x16: rust port differs from live ffmpeg");
    }
    {
        const PKT: &str = "0001000000000000000000003847840102040800";
        let pkt = hex(PKT);
        let avi = avimux::mux_avi(&[pkt.as_slice()], 32, 32, "RV40", &[]);
        let avif = tmp.join("rv40_32x32.avi");
        let yuvf = tmp.join("rv40_32x32_live.yuv");
        std::fs::write(&avif, &avi).unwrap();
        let out = std::process::Command::new(&ff)
            .args(["-y", "-hide_banner", "-loglevel", "error", "-cpuflags", "0", "-c:v", "rv40", "-i"])
            .arg(&avif)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&yuvf)
            .output()
            .unwrap();
        assert!(out.status.success(), "rv40_32x32: ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
        let oracle = std::fs::read(&yuvf).unwrap();
        let planes = decode_frame(&pkt, 32, 32, false, &[]);
        let mut got = Vec::new();
        for p in &planes { got.extend_from_slice(p); }
        assert_eq!(got, oracle, "rv40_32x32: rust port differs from live ffmpeg");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
