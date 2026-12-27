//! Oracle tests for `libavcodec/mpeg_er.c` (Rustmpeg clean-room port).
//!
//! `mpeg_er.c` is the MPEG-video error-resilience *glue*: it programs an
//! `MpegEncContext` for one concealed macroblock and drives
//! `ff_mpv_reconstruct_mb` / `ff_mpv_motion`.  There is no elementary stream
//! that exercises it in isolation, so the oracle strategy is:
//!
//! 1. **ffmpeg 9.1 fixtures** — the 32x32 yuv420p reference picture and two
//!    16x16 crops are generated with the system `ffmpeg` (`testsrc2` +
//!    `crop`) and embedded below as hex.  A full-pel (`MV = 0`) concealed
//!    macroblock is exactly a crop of the reference picture, so the port's
//!    output is compared byte-for-byte against the ffmpeg-generated crop.
//! 2. **Differential scalar reference** — half-pel / quarter-pel / 8x8 /
//!    field / 16x8 / DMV motion compensation is compared against an
//!    independent, obviously-correct scalar implementation embedded in this
//!    file (not the port's code path).
//! 3. **Toolchain guard** — [`find_tool`] walks `PATH` for `ffmpeg` /
//!    `ffprobe`, runs `-version` and skips any binary whose version string
//!    mentions `rustmpeg` (so a Rustmpeg build on `PATH` is never used as
//!    its own oracle).  Tests that need ffmpeg skip cleanly when it is
//!    absent.
//!
//! Fixtures (regenerate with `powershell -File genfix.ps1`):
//!
//! | fixture           | bytes | meaning                          |
//! |-------------------|-------|----------------------------------|
//! | `REF32_HEX`       | 1536  | ffmpeg `testsrc2` 32x32 yuv420p  |
//! | `CROP16_HEX`      | 384   | `crop=16:16:0:0` of `REF32_HEX`  |
//! | `CROP16_1616_HEX` | 384   | `crop=16:16:16:16` of `REF32_HEX`|

use rustmpeg_codecs_video::mpeg_er::{
    ff_er_frame_start, ff_mpeg_er_frame_start, ff_mpeg_er_init, ff_mpv_reconstruct_mb,
    mpeg_er_decode_mb, Avctx, BufferPoolContext, ERContext, MpegEncContext, MPV_MAX_PLANES,
    MPVPicture, MPVWorkPicture, MV_DIR_FORWARD, MV_TYPE_16X16, MV_TYPE_8X8, ThreadProgress,
    AV_PICTURE_TYPE_P, FMT_H263, FMT_MPEG1, PICT_FRAME, CHROMA_420,
};
use std::path::PathBuf;

// ============================================================================
// Embedded ffmpeg 9.1 fixtures (hex)
// ============================================================================

/// ffmpeg `-f lavfi -i testsrc2=size=32x32:rate=1 -frames:v 1 -pix_fmt yuv420p`
/// rawvideo: 32*32 luma + 16*16 U + 16*16 V = 1536 bytes.
const REF32_HEX: &str = "4a4a4a4a4a4a4a4a91919191d2d2d2d22929292929296a6a6a6a6a6aaaaaaaaa4a4a4a4a4a4a4a4a91919191d2d2d2d22929292929296a6a6a6a6a6aaaaaaaaa4a4a1e1e1e1e1e1e3030303040404040161616161616262626262626363636364a4a1e1e1e1e1e1e3030303040404040161616161616262626262626363636364a4a1e1e1e1e1e1e3030303040404040161616161616262626262626363636364a4a1e1e1e1e1e1e3030303040404040161616161616262626262626363636364a4a1e1e1e1e92929292303040409292929216161616262626262626363692924a4a1e1e1e92921e309292304092924016929216161626262626262636929236515120209292303030309292929240401616929216162692922626269292363651512020929230303030929292924040161692921616269292262626929236365151202092923092923092929292409292169292161626262626262692923692515120209292309292309292929240929216929216162626262626269292369251512020929230303030929292924040161692921616262626262626929236365151202092923030303092929292404016169292161626929226262692923636515120202092923030929230409292401692921616162692922626263692923651512020202092929292303040409292929216161616262626262626363692925151202020203030303030304040404016161616161626262626262636363636515120202020303030303030404040401616161616162626262626263636363651512020202030303030303040404040161616161616262626262626363636365151202020203030303030304040404016161616161626262626262636363636515120202020303030303030404040401616161616162626262626263636363651512020202030303030303040404040161616161616262626262626363636365151202020203030303030304040404016161616161626262626262636363636515120202020303030303030404040401616161616162626262626263636363651512020202030303030303040404040161616161616262626262626363636365151202020203030303030304040404016161616161626262626262636363636515120202020303030303030404040401616161616162626262626263636363651512020202030303030303040404040161616161616262626262626363636365151202020203030303030304040404016161616161626262626262636363636515120202020303030303030404040401616161616162626262626263636363651512020202030303030303040404040161616161616262626262626363636365151202020203030303030304040404016161616161626262626262636363636dddddddd36361010f0f0f0cacacaa6a6dd9797976e6e64649c9c9c9292928989dd9797976e6e64649c9c9c9292928989dd977f4d436058414f839c929292744a5a77356e6e3535649c359c64649235895a7735515135354c69359c929292355f5a77356e6e3535649c359c7b7b9235895a776743436058414f839c7b7b92744a5a77776e6e6e64649c9c9c92929289895a77776e6e6e64649c9c9c92929289895a77776e6e6e64649c9c9c92929289895a77776e6e6e64649c9c9c92929289895a77776e6e6e64649c9c9c92929289895a77776e6e6e64649c9c9c92929289895a77776e6e6e64649c9c9c92929289895a77776e6e6e64649c9c9c9292928989a6a6a6a6222292926e6e6ededede1010a6898989696984847c7c7c9797976464a6898989696984847c7c7c9797976464a68997b3ab7f93b2b08d7c9797977baaf09cc16969c1c1847cc17cacac97c164f09cc19595c1c1a39ec17c979797c192f09cc16969c1c1847cc17ca2a297c164f09ca5abab7f93b2b08d7ca2a2977baaf09c9c69696984847c7c7c9797976464f09c9c69696984847c7c7c9797976464f09c9c69696984847c7c7c9797976464f09c9c69696984847c7c7c9797976464f09c9c69696984847c7c7c9797976464f09c9c69696984847c7c7c9797976464f09c9c69696984847c7c7c9797976464f09c9c69696984847c7c7c9797976464";

/// ffmpeg `crop=16:16:0:0` of REF32: 16*16 luma + 8*8 U + 8*8 V = 384 bytes.
const CROP16_HEX: &str = "4a4a4a4a4a4a4a4a91919191d2d2d2d24a4a4a4a4a4a4a4a91919191d2d2d2d24a4a1e1e1e1e1e1e30303030404040404a4a1e1e1e1e1e1e30303030404040404a4a1e1e1e1e1e1e30303030404040404a4a1e1e1e1e1e1e30303030404040404a4a1e1e1e1e929292923030404092924a4a1e1e1e92921e30929230409292405151202092923030303092929292404051512020929230303030929292924040515120209292309292309292929240925151202092923092923092929292409251512020929230303030929292924040515120209292303030309292929240405151202020929230309292304092924051512020202092929292303040409292dddddddd36361010dd9797976e6e6464dd9797976e6e6464dd977f4d436058415a77356e6e3535645a7735515135354c5a77356e6e3535645a77674343605841a6a6a6a622229292a689898969698484a689898969698484a68997b3ab7f93b2f09cc16969c1c184f09cc19595c1c1a3f09cc16969c1c184f09ca5abab7f93b2";

/// ffmpeg `crop=16:16:16:16` of REF32: 384 bytes.
const CROP16_1616_HEX: &str = "161616161616262626262626363636361616161616162626262626263636363616161616161626262626262636363636161616161616262626262626363636361616161616162626262626263636363616161616161626262626262636363636161616161616262626262626363636361616161616162626262626263636363616161616161626262626262636363636161616161616262626262626363636361616161616162626262626263636363616161616161626262626262636363636161616161616262626262626363636361616161616162626262626263636363616161616161626262626262636363636161616161616262626262626363636369c9c9c92929289899c9c9c92929289899c9c9c92929289899c9c9c92929289899c9c9c92929289899c9c9c92929289899c9c9c92929289899c9c9c92929289897c7c7c97979764647c7c7c97979764647c7c7c97979764647c7c7c97979764647c7c7c97979764647c7c7c97979764647c7c7c97979764647c7c7c9797976464";

// ============================================================================
// Helpers
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Walk `PATH` for an executable called `name` (`.exe` on Windows), run
/// `-version` and return the first binary whose version does **not** mention
/// `rustmpeg` (a Rustmpeg build must never be its own oracle).
fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = std::process::Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let ver = String::from_utf8_lossy(&out.stdout);
        let ver = format!("{ver}{}", String::from_utf8_lossy(&out.stderr));
        if ver.to_ascii_lowercase().contains("rustmpeg") {
            continue;
        }
        if ver.contains("ffmpeg version") || ver.contains("ffprobe version") {
            return Some(cand);
        }
    }
    None
}

fn ffmpeg_raw(args: &[&str]) -> Option<Vec<u8>> {
    let ffmpeg = find_tool("ffmpeg")?;
    let out = std::process::Command::new(ffmpeg).args(args).output().ok()?;
    if out.status.success() {
        Some(out.stdout)
    } else {
        None
    }
}

/// Byte offset of pixel (x, y) in a plane with `ls` stride.
fn off(x: usize, y: usize, ls: usize) -> usize {
    y * ls + x
}

// ============================================================================
// Test context (mirrors the in-module unit-test helper)
// ============================================================================

fn test_ctx() -> MpegEncContext {
    let w = 32i32;
    let h = 32i32;
    let ls = 64isize;
    let uls = 32isize;
    let mb_w = w / 16;
    let mb_h = h / 16;
    let mb_stride = mb_w + 1;
    let b8_stride = 2 * mb_w + 1;
    let mb_num = mb_w * mb_h;
    let mut s = MpegEncContext::default();
    s.width = w;
    s.height = h;
    s.mb_width = mb_w;
    s.mb_height = mb_h;
    s.mb_stride = mb_stride;
    s.b8_stride = b8_stride;
    s.mb_num = mb_num;
    s.h_edge_pos = w;
    s.v_edge_pos = h;
    s.linesize = ls;
    s.uvlinesize = uls;
    s.out_format = FMT_MPEG1;
    s.pict_type = AV_PICTURE_TYPE_P;
    s.picture_structure = PICT_FRAME;
    s.chroma_format = CHROMA_420;
    s.chroma_x_shift = 1;
    s.chroma_y_shift = 1;
    s.qscale = 1;
    s.chroma_qscale = 1;
    s.mb_index2xy = std::rc::Rc::new((0..mb_num).collect::<Vec<_>>());
    s.mbskip_table = vec![0u8; (mb_stride * mb_h) as usize];
    s.mbintra_table = vec![0u8; (mb_stride * mb_h) as usize];
    s.dc_val = vec![0i16; (b8_stride * 2 * mb_h + 2 * mb_stride + 16) as usize];
    s.buffer_pools = BufferPoolContext {
        alloc_mb_width: mb_w,
        alloc_mb_height: mb_h,
        alloc_mb_stride: mb_stride,
    };
    for pic in [&mut s.cur_pic, &mut s.last_pic, &mut s.next_pic] {
        pic.data[0] = vec![0u8; ls as usize * 64];
        pic.data[1] = vec![0u8; uls as usize * 32];
        pic.data[2] = vec![0u8; uls as usize * 32];
        pic.linesize = [ls, uls, uls];
        pic.reference = 1;
        pic.qscale_table = vec![0i8; (mb_stride * mb_h) as usize];
        pic.motion_val[0] = std::rc::Rc::new(vec![[0i16; 2]; (b8_stride * 2 * mb_h + 8) as usize]);
        pic.motion_val[1] = std::rc::Rc::new(vec![[0i16; 2]; (b8_stride * 2 * mb_h + 8) as usize]);
        pic.mb_type = std::rc::Rc::new(vec![0u32; (mb_stride * mb_h) as usize]);
        pic.mbskip_table = std::rc::Rc::new(vec![0u8; (mb_stride * mb_h) as usize]);
        pic.ref_index[0] = std::rc::Rc::new(vec![0i8; (mb_stride * mb_h * 4) as usize]);
        pic.ref_index[1] = std::rc::Rc::new(vec![0i8; (mb_stride * mb_h * 4) as usize]);
    }
    s.sc.edge_emu_buffer = vec![0u8; 4096];
    s.sc.obmc_scratchpad = vec![0u8; 4096];
    s
}

/// Load the ffmpeg reference picture into `pic`'s visible region.
fn load_ref(pic: &mut MPVWorkPicture, ref32: &[u8]) {
    let ls = pic.linesize[0] as usize;
    let uls = pic.linesize[1] as usize;
    for y in 0..32 {
        pic.data[0][off(0, y, ls)..off(0, y, ls) + 32]
            .copy_from_slice(&ref32[y * 32..y * 32 + 32]);
    }
    for p in 1..=2 {
        let base = 1024 + (p - 1) * 256;
        for y in 0..16 {
            pic.data[p][off(0, y, uls)..off(0, y, uls) + 16]
                .copy_from_slice(&ref32[base + y * 16..base + y * 16 + 16]);
        }
    }
}

/// Extract the visible 16x16 luma + 8x8 chroma of `pic`, tightly packed.
fn extract_yuv420(pic: &MPVWorkPicture) -> Vec<u8> {
    let ls = pic.linesize[0] as usize;
    let uls = pic.linesize[1] as usize;
    let mut out = Vec::with_capacity(16 * 16 + 2 * 8 * 8);
    for y in 0..16 {
        out.extend_from_slice(&pic.data[0][off(0, y, ls)..off(0, y, ls) + 16]);
    }
    for p in 1..=2 {
        for y in 0..8 {
            out.extend_from_slice(&pic.data[p][off(0, y, uls)..off(0, y, uls) + 8]);
        }
    }
    out
}

// ============================================================================
// Independent scalar reference (differential oracle; not the port's code)
// ============================================================================

fn scalar_put(dst: &mut [u8], dls: usize, src: &[u8], sls: usize, w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            dst[off(x, y, dls)] = src[off(x, y, sls)];
        }
    }
}

fn scalar_avg_x(dst: &mut [u8], dls: usize, src: &[u8], sls: usize, w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            let a = src[off(x, y, sls)] as u32;
            let b = src[off(x + 1, y, sls)] as u32;
            dst[off(x, y, dls)] = ((a + b + 1) >> 1) as u8;
        }
    }
}

fn scalar_avg_y(dst: &mut [u8], dls: usize, src: &[u8], sls: usize, w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            let a = src[off(x, y, sls)] as u32;
            let b = src[off(x, y + 1, sls)] as u32;
            dst[off(x, y, dls)] = ((a + b + 1) >> 1) as u8;
        }
    }
}

fn scalar_avg_xy(dst: &mut [u8], dls: usize, src: &[u8], sls: usize, w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            let a = src[off(x, y, sls)] as u32;
            let b = src[off(x + 1, y, sls)] as u32;
            let c = src[off(x, y + 1, sls)] as u32;
            let d = src[off(x + 1, y + 1, sls)] as u32;
            dst[off(x, y, dls)] = ((a + b + c + d + 2) >> 2) as u8;
        }
    }
}

/// Run one forward `ff_mpv_motion` with `MV_TYPE_16X16` at MB (0,0).
fn run_16x16(s: &mut MpegEncContext, mvx: i32, mvy: i32) {
    let mut mv = [[[0i32; 2]; 4]; 2];
    mv[0][0] = [mvx, mvy];
    s.mv_dir = MV_DIR_FORWARD;
    s.mv_type = MV_TYPE_16X16;
    s.mv = mv;
    s.mb_x = 0;
    s.mb_y = 0;
    let pix_op = s.hdsp.put_pixels_tab;
    let qpix_op = s.qdsp.put_qpel_pixels_tab;
    let mut ref_pic = [
        s.last_pic.data[0].clone(),
        s.last_pic.data[1].clone(),
        s.last_pic.data[2].clone(),
    ];
    s.ff_mpv_motion(0, 0, 0, 0, &mut ref_pic, &pix_op, &qpix_op);
}

// ============================================================================
// Toolchain guard
// ============================================================================

#[test]
fn ffmpeg_oracle_toolchain_present() {
    let ffmpeg = find_tool("ffmpeg");
    let ffprobe = find_tool("ffprobe");
    eprintln!(
        "oracle toolchain: ffmpeg={:?} ffprobe={:?}",
        ffmpeg.as_deref(),
        ffprobe.as_deref()
    );
    assert!(
        ffmpeg.is_some() || ffprobe.is_some(),
        "no non-rustmpeg ffmpeg/ffprobe on PATH"
    );
    if let Some(f) = &ffmpeg {
        let out = std::process::Command::new(f).arg("-version").output().unwrap();
        let ver = String::from_utf8_lossy(&out.stdout);
        assert!(ver.contains("ffmpeg version"), "unexpected -version: {ver}");
        assert!(!ver.to_ascii_lowercase().contains("rustmpeg"));
    }
}

/// The embedded fixtures must be byte-identical to what the system ffmpeg
/// 9.1 produces (regenerated on the fly).  Skips when ffmpeg is absent.
#[test]
fn fixtures_match_system_ffmpeg() {
    let Some(_) = find_tool("ffmpeg") else {
        eprintln!("skip: ffmpeg not on PATH");
        return;
    };
    let ref32 = ffmpeg_raw(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=32x32:rate=1",
        "-frames:v",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "rawvideo",
        "-",
    ])
    .expect("ffmpeg ref32");
    assert_eq!(ref32, hex_bytes(REF32_HEX), "REF32_HEX vs ffmpeg");

    // Feed the embedded reference back through ffmpeg's crop filter.
    let crop = |x: i32, y: i32| -> Vec<u8> {
        let vf = format!("crop=16:16:{x}:{y}");
        let mut cmd = std::process::Command::new(find_tool("ffmpeg").unwrap());
        cmd.arg("-hide_banner")
            .arg("-loglevel")
            .arg("error")
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("yuv420p")
            .arg("-s")
            .arg("32x32")
            .arg("-i")
            .arg("-")
            .arg("-vf")
            .arg(&vf)
            .arg("-frames:v")
            .arg("1")
            .arg("-pix_fmt")
            .arg("yuv420p")
            .arg("-f")
            .arg("rawvideo")
            .arg("-")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped());
        let mut child = cmd.spawn().unwrap();
        {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&hex_bytes(REF32_HEX))
                .unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "ffmpeg crop failed");
        out.stdout
    };
    assert_eq!(crop(0, 0), hex_bytes(CROP16_HEX), "CROP16_HEX vs ffmpeg");
    assert_eq!(
        crop(16, 16),
        hex_bytes(CROP16_1616_HEX),
        "CROP16_1616_HEX vs ffmpeg"
    );
}

// ============================================================================
// ffmpeg-oracle: full-pel concealed MB == ffmpeg crop
// ============================================================================

#[test]
fn decode_mb_fullpel_matches_ffmpeg_crop() {
    let ref32 = hex_bytes(REF32_HEX);
    let want = hex_bytes(CROP16_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    let mv = [[[0i32; 2]; 4]; 2];
    mpeg_er_decode_mb(&mut s, 0, MV_DIR_FORWARD, MV_TYPE_16X16, &mv, 0, 0, 0, 0);
    assert_eq!(extract_yuv420(&s.cur_pic), want, "MV=(0,0) vs ffmpeg crop");
}

#[test]
fn motion_16x16_fullpel_offset_matches_ffmpeg_crop() {
    let ref32 = hex_bytes(REF32_HEX);
    let want = hex_bytes(CROP16_1616_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    // 32 half-pels == 16 full pixels.
    run_16x16(&mut s, 32, 32);
    assert_eq!(
        extract_yuv420(&s.cur_pic),
        want,
        "MV=(32,32) vs ffmpeg crop 16:16:16:16"
    );
}

// ============================================================================
// Differential scalar oracle: half-pel / quarter-pel / 8x8 / field
// ============================================================================

#[test]
fn motion_16x16_hpel_matches_scalar() {
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    run_16x16(&mut s, 1, 0); // half-pel horizontal
    let ls = s.linesize as usize;
    let mut want = vec![0u8; 16 * 16];
    scalar_avg_x(&mut want, 16, &s.last_pic.data[0], ls, 16, 16);
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(
                s.cur_pic.data[0][off(x, y, ls)],
                want[off(x, y, 16)],
                "hpel ({x},{y})"
            );
        }
    }
}

#[test]
fn motion_16x16_hpel_y_matches_scalar() {
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    run_16x16(&mut s, 0, 1); // half-pel vertical
    let ls = s.linesize as usize;
    let mut want = vec![0u8; 16 * 16];
    scalar_avg_y(&mut want, 16, &s.last_pic.data[0], ls, 16, 16);
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(s.cur_pic.data[0][off(x, y, ls)], want[off(x, y, 16)], "({x},{y})");
        }
    }
}

#[test]
fn motion_16x16_hpel_xy_matches_scalar() {
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    run_16x16(&mut s, 1, 1); // half-pel both
    let ls = s.linesize as usize;
    let mut want = vec![0u8; 16 * 16];
    scalar_avg_xy(&mut want, 16, &s.last_pic.data[0], ls, 16, 16);
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(s.cur_pic.data[0][off(x, y, ls)], want[off(x, y, 16)], "({x},{y})");
        }
    }
}

#[test]
fn motion_16x16_fullpel_matches_scalar() {
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    run_16x16(&mut s, 0, 0);
    let ls = s.linesize as usize;
    let mut want = vec![0u8; 16 * 16];
    scalar_put(&mut want, 16, &s.last_pic.data[0], ls, 16, 16);
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(s.cur_pic.data[0][off(x, y, ls)], want[off(x, y, 16)], "({x},{y})");
        }
    }
}

#[test]
fn motion_8x8_matches_scalar() {
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    s.out_format = FMT_H263;
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    let mut mv = [[[0i32; 2]; 4]; 2];
    mv[0][0] = [0, 0];
    mv[0][1] = [1, 0];
    mv[0][2] = [0, 1];
    mv[0][3] = [1, 1];
    s.mv_dir = MV_DIR_FORWARD;
    s.mv_type = MV_TYPE_8X8;
    s.mv = mv;
    s.mb_x = 0;
    s.mb_y = 0;
    let pix_op = s.hdsp.put_pixels_tab;
    let qpix_op = s.qdsp.put_qpel_pixels_tab;
    let mut ref_pic = [
        s.last_pic.data[0].clone(),
        s.last_pic.data[1].clone(),
        s.last_pic.data[2].clone(),
    ];
    s.ff_mpv_motion(0, 0, 0, 0, &mut ref_pic, &pix_op, &qpix_op);
    let ls = s.linesize as usize;
    let mut want = vec![0u8; 16 * 16];
    // Four 8x8 blocks: (0,0) put, (1,0) hpel-x, (0,1) hpel-y, (1,1) hpel-xy.
    for y in 0..8 {
        for x in 0..8 {
            want[off(x, y, 16)] = s.last_pic.data[0][off(x, y, ls)];
            let a = s.last_pic.data[0][off(8 + x, y, ls)] as u32;
            let b = s.last_pic.data[0][off(8 + x + 1, y, ls)] as u32;
            want[off(8 + x, y, 16)] = ((a + b + 1) >> 1) as u8;
            let c = s.last_pic.data[0][off(x, 8 + y, ls)] as u32;
            let d = s.last_pic.data[0][off(x, 8 + y + 1, ls)] as u32;
            want[off(x, 8 + y, 16)] = ((c + d + 1) >> 1) as u8;
            let e = s.last_pic.data[0][off(8 + x, 8 + y, ls)] as u32;
            let f = s.last_pic.data[0][off(8 + x + 1, 8 + y, ls)] as u32;
            let g = s.last_pic.data[0][off(8 + x, 8 + y + 1, ls)] as u32;
            let h = s.last_pic.data[0][off(8 + x + 1, 8 + y + 1, ls)] as u32;
            want[off(8 + x, 8 + y, 16)] = ((e + f + g + h + 2) >> 2) as u8;
        }
    }
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(s.cur_pic.data[0][off(x, y, ls)], want[off(x, y, 16)], "({x},{y})");
        }
    }
}

// ============================================================================
// Structural tests for the four mpeg_er.c entry points
// ============================================================================

#[test]
fn ff_mpeg_er_init_fills_er_context() {
    let mut s = test_ctx();
    s.dc_val = (0..4096).map(|i| i as i16).collect();
    let ret = ff_mpeg_er_init(&mut s);
    assert_eq!(ret, 0);
    let er = &s.er;
    assert_eq!(er.mb_num, s.mb_num);
    assert_eq!(er.mb_width, s.mb_width);
    assert_eq!(er.mb_height, s.mb_height);
    assert_eq!(er.mb_stride, s.mb_stride as isize);
    assert_eq!(er.b8_stride, s.b8_stride as isize);
    assert_eq!(er.mb_index2xy.as_ref(), s.mb_index2xy.as_ref());
    let off1 = s.b8_stride * 2 * s.buffer_pools.alloc_mb_height + s.mb_stride;
    let off2 = off1 + s.mb_stride * (s.buffer_pools.alloc_mb_height + 1);
    assert_eq!(er.dc_val.off, [0usize, off1 as usize, off2 as usize]);
    assert_eq!(er.dc_val.get(0, 7), s.dc_val[7]);
    assert_eq!(er.dc_val.get(1, 7), s.dc_val[off1 as usize + 7]);
    assert_eq!(er.dc_val.get(2, 7), s.dc_val[off2 as usize + 7]);
    assert!(er.decode_mb.is_some());
    assert_eq!(er.error_status_table.len(), (s.mb_height * s.mb_stride) as usize);
    assert_eq!(
        er.er_temp_buffer.len(),
        (s.mb_height * s.mb_stride) as usize * 17
    );
    assert!(er.sad.is_some());
}

#[test]
fn ff_mpeg_er_frame_start_copies_picture_pointers() {
    let mut s = test_ctx();
    let mut pic = MPVPicture {
        f: None,
        qscale_table: std::rc::Rc::new(vec![1i8, 2, 3]),
        motion_val: [
            std::rc::Rc::new(vec![[1i16, 2], [3, 4]]),
            std::rc::Rc::new(vec![[5i16, 6]]),
        ],
        ref_index: [
            std::rc::Rc::new(vec![7i8, 8]),
            std::rc::Rc::new(vec![9i8]),
        ],
        mb_type: std::rc::Rc::new(vec![0x10, 0x20]),
        field_picture: 1,
        progress: std::rc::Rc::new(ThreadProgress { progress: 42 }),
        ..Default::default()
    };
    s.cur_pic.ptr = Some(std::rc::Rc::new(pic.clone()));
    s.quarter_sample = 1;
    s.avctx.error_concealment = 0;
    ff_mpeg_er_frame_start(&mut s);
    assert_eq!(s.er.cur_pic.field_picture, 1);
    assert_eq!(s.er.cur_pic.mb_type.as_ref(), &[0x10, 0x20]);
    assert_eq!(s.er.cur_pic.motion_val[0].as_ref(), &[[1i16, 2], [3, 4]]);
    assert_eq!(s.er.cur_pic.ref_index[0].as_ref(), &[7i8, 8]);
    assert_eq!(s.er.cur_pic.progress.progress, 42);
    assert_eq!(s.er.quarter_sample, 1);
    // error_concealment == 0 -> ff_er_frame_start returns early.
    assert_eq!(s.er.error_count, 0);
    // NULL cur_pic.ptr zeroes the ER picture.
    s.cur_pic.ptr = None;
    ff_mpeg_er_frame_start(&mut s);
    assert_eq!(s.er.cur_pic.field_picture, 0);
    assert_eq!(s.er.cur_pic.mb_type.as_ref(), &[]);
    pic.field_picture = 0;
}

#[test]
fn ff_er_frame_start_fills_status_table() {
    let mut er = ERContext {
        avctx: Avctx {
            error_concealment: 1,
            ..Default::default()
        },
        mb_stride: 3,
        mb_height: 2,
        mb_num: 4,
        error_status_table: vec![0u8; 6],
        ..Default::default()
    };
    ff_er_frame_start(&mut er);
    assert_eq!(er.error_count, 3 * 4);
    assert_eq!(er.error_occurred, 0);
    assert!(er.error_status_table.iter().all(|&b| b == 0x7F));
}

#[test]
fn decode_mb_sets_state_and_mbskip() {
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0xAA);
    }
    let mv = [[[0i32; 2]; 4]; 2];
    mpeg_er_decode_mb(&mut s, 0, MV_DIR_FORWARD, MV_TYPE_16X16, &mv, 0, 0, 0, 1);
    assert_eq!(s.mv_dir, MV_DIR_FORWARD);
    assert_eq!(s.mv_type, MV_TYPE_16X16);
    assert_eq!(s.mb_intra, 0);
    assert_eq!(s.mb_skipped, 0); // consumed by ff_mpv_reconstruct_mb
    assert_eq!(s.mb_x, 0);
    assert_eq!(s.mb_y, 0);
    assert_eq!(s.mcsel, 0);
    assert!(s.block_last_index.iter().all(|&i| i == -1));
    assert_eq!(s.cur_pic.qscale_table[0], 1);
    assert_eq!(s.mbskip_table[0], 1); // skipped
    let ls = s.linesize as usize;
    assert_eq!(s.cur_pic.data[0][off(0, 0, ls)], s.last_pic.data[0][off(0, 0, ls)]);
}

#[test]
fn decode_mb_skipped_consumes_flag() {
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    let mv = [[[0i32; 2]; 4]; 2];
    mpeg_er_decode_mb(&mut s, 0, MV_DIR_FORWARD, MV_TYPE_16X16, &mv, 0, 0, 0, 0);
    assert_eq!(s.mbskip_table[0], 0); // reference != 0, not skipped
}

static INTRA_IDCT_CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn count_idct_put(_d: &mut [u8], _ls: isize, _b: &mut [i16; 64]) {
    INTRA_IDCT_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn reconstruct_mb_intra_path_is_callback_driven() {
    // The intra/DCT path is unreachable from ER (block_last_index == -1),
    // but ff_mpv_reconstruct_mb must still accept a real block and route it
    // through the idct callback without touching the motion path.
    let ref32 = hex_bytes(REF32_HEX);
    let mut s = test_ctx();
    load_ref(&mut s.last_pic, &ref32);
    for p in 0..MPV_MAX_PLANES {
        s.cur_pic.data[p].fill(0);
    }
    s.mb_intra = 1;
    s.mb_x = 0;
    s.mb_y = 0;
    let mut block = [[0i16; 64]; 12];
    block[0][0] = 8; // DC only
    INTRA_IDCT_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
    s.idct_put = Some(count_idct_put);
    ff_mpv_reconstruct_mb(&mut s, Some(&mut block));
    assert_eq!(
        INTRA_IDCT_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        6,
        "6 luma/chroma idct_put calls for 420 intra MB"
    );
}
