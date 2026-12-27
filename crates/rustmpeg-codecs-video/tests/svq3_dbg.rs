//! Temporary SVQ3 debug test: map output frames to packets, dump per-MB diffs.
use std::path::Path;

fn asset_bytes(dir: &str, name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(dir).join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn unhex(s: &str) -> Vec<u8> {
    let s = s.trim();
    s.as_bytes().chunks_exact(2).map(|p| {
        let hi = (p[0] as char).to_digit(16).unwrap();
        let lo = (p[1] as char).to_digit(16).unwrap();
        ((hi << 4) | lo) as u8
    }).collect()
}

#[test]
fn svq3_dbg_map_frames() {
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SVQ3;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::Decoder as _;
    use rustmpeg_codecs_video::Svq3Decoder;
    use rustmpeg_util::AVPacket;

    let extra = asset_bytes("svq3", "extradata.bin");
    let pkts: Vec<Vec<u8>> = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/svq3/pkts.hex"))
        .unwrap().lines().filter(|l| !l.trim().is_empty()).map(unhex).collect();
    let ref_yuv = asset_bytes("svq3", "ref.yuv");
    let w = 284usize; let h = 240usize; let fsz = w * h * 3 / 2;

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SVQ3);
    par.width = w as i32; par.height = h as i32; par.extradata = extra;
    let mut dec = Svq3Decoder::new();
    dec.open(&par).expect("open");

    let planes = [(0usize, w, h), (1, w / 2, h / 2), (2, w / 2, h / 2)];
    let mut frames: Vec<(usize, Vec<u8>)> = Vec::new(); // (packet idx, pixels)
    for (i, pkt) in pkts.iter().enumerate() {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    let mut raw = Vec::with_capacity(fsz);
                    for &(p, pw, ph) in planes.iter() {
                        let ls = f.linesize[p] as usize;
                        let plane = f.plane(p);
                        for y in 0..ph { raw.extend_from_slice(&plane[y * ls..y * ls + pw]); }
                    }
                    frames.push((i, raw.clone()));
                }
                Err(_) => break,
            }
        }
    }
    dec.send_packet(None).unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => {
                let mut raw = Vec::with_capacity(fsz);
                for &(p, pw, ph) in planes.iter() {
                    let ls = f.linesize[p] as usize;
                    let plane = f.plane(p);
                    for y in 0..ph { raw.extend_from_slice(&plane[y * ls..y * ls + pw]); }
                }
                frames.push((usize::MAX, raw.clone()));
            }
            Err(_) => break,
        }
    }
    eprintln!("total output frames: {}", frames.len());
    for (idx, (pkt, raw)) in frames.iter().enumerate() {
        let want = &ref_yuv[idx * fsz..(idx + 1) * fsz];
        let first = raw.iter().zip(want.iter()).position(|(a, b)| a != b);
        let ndiff = raw.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        eprintln!("frame {idx} from pkt {pkt}: first_diff={:?} ndiff={ndiff}", first);
        // per-MB diff summary (luma only)
        if let Some(fp) = first {
            let mb_x = (fp % w) / 16; let mb_y = (fp / w) / 16;
            eprintln!("   first diff at Y row={} col={} -> MB({},{})", fp / w, fp % w, mb_x, mb_y);
            // count differing MBs
            let mut mb_diff = Vec::new();
            for my in 0..(h / 16) {
                for mx in 0..(w / 16) {
                    let mut d = 0;
                    for y in 0..16 {
                        let row = (my * 16 + y) * w + mx * 16;
                        for x in 0..16 {
                            if raw[row + x] != want[row + x] { d += 1; }
                        }
                    }
                    if d > 0 { mb_diff.push((mx, my, d)); }
                }
            }
            eprintln!("   differing luma MBs ({}): {:?}", mb_diff.len(), &mb_diff[..mb_diff.len().min(40)]);
        }
        std::fs::write(format!("C:\\Users\\gupta\\AppData\\Local\\Temp\\opencode\\w337_svq3c\\rust_frame_{idx}.yuv"), raw).unwrap();
    }
}
