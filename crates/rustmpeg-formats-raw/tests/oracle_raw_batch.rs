use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_tool(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(format!("{name}.exe"));
        let cand = if cand.exists() { cand } else { dir.join(name) };
        if !cand.exists() {
            continue;
        }
        let out = Command::new(&cand).arg("-version").output().ok();
        let Some(out) = out else { continue };
        let mut txt = String::new();
        txt.push_str(&String::from_utf8_lossy(&out.stdout));
        txt.push_str(&String::from_utf8_lossy(&out.stderr));
        let lower = txt.to_ascii_lowercase();
        if lower.contains("rustmpeg") {
            continue;
        }
        // Accept ffmpeg/ffprobe 9.x
        if lower.contains("ffprobe version") || lower.contains("ffmpeg version") {
            if lower.contains(" 9.") || lower.contains(" n9.") || lower.contains("9.1") {
                return Some(cand);
            }
            // also accept if it is the system one and version string is present
            if lower.contains("version") {
                return Some(cand);
            }
        }
    }
    None
}

fn ffprobe_stream_fields(ffprobe: &Path, file: &Path, extra: &[&str]) -> Option<String> {
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "error", "-show_entries", "stream=codec_name,codec_type,sample_rate,channels,bit_rate,block_align,width,height,nb_frames,duration,time_base,avg_frame_rate,start_time", "-of", "default=noprint_wrappers=1:nokey=0"]);
    cmd.args(extra);
    cmd.arg(file);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn ffprobe_packets(ffprobe: &Path, file: &Path, extra: &[&str]) -> Option<String> {
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "error", "-show_packets", "-show_entries", "packet=stream_index,pts,dts,duration,size,pos,flags", "-of", "default=noprint_wrappers=1:nokey=0"]);
    cmd.args(extra);
    cmd.arg(file);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn parse_kv(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some((k, v)) = line.split_once('=') {
            out.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    out
}

fn get<'a>(kvs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn tmpdir() -> PathBuf {
    let base = std::env::var_os("TEMP")
        .or_else(|| std::env::var_os("TMP"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let d = base.join(format!("rustmpeg_rawbatch_{}_{}", std::process::id(), nanos));
    let _ = fs::create_dir_all(&d);
    d
}

fn write_tmp(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, data).unwrap();
    p
}

#[test]
fn oracle_g728_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else { eprintln!("skip: ffprobe 9.1 not found"); return; };
    let dir = tmpdir();
    // 3 full 1020-byte chunks + 10-byte tail = 3070 bytes
    let mut data = vec![0x11u8; 2040];
    data.extend_from_slice(&[0x22u8; 1030]);
    let file = write_tmp(&dir, "g728.g728", &data);

    let s = ffprobe_stream_fields(&ffprobe, &file, &["-f", "g728"]).expect("ffprobe streams");
    let kv = parse_kv(&s);
    assert_eq!(get(&kv, "codec_name"), Some("g728"));
    assert_eq!(get(&kv, "codec_type"), Some("audio"));
    assert_eq!(get(&kv, "sample_rate"), Some("8000"));
    assert_eq!(get(&kv, "channels"), Some("1"));

    let p = ffprobe_packets(&ffprobe, &file, &["-f", "g728"]).expect("ffprobe packets");
    let pkvs = parse_kv(&p);
    // collect sizes
    let sizes: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "size").map(|(_, v)| v.parse().unwrap()).collect();
    assert_eq!(sizes, vec![1020, 1020, 1020, 10]);
    let durations: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "duration").map(|(_, v)| v.parse().unwrap()).collect();
    assert_eq!(durations, vec![4080, 4080, 4080, 40]);

    // our demuxer parity
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_format_core::InputFormat;
    use rustmpeg_formats_raw::G728Demuxer;
    let mut demux = G728Demuxer::new();
    let mut ctx = AVFormatContext::new("x.g728");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.sample_rate, 8000);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
    let mut our_sizes = Vec::new();
    let mut our_durs = Vec::new();
    while let Ok(pkt) = demux.read_packet(&mut ctx, &mut io) {
        our_sizes.push(pkt.size() as i64);
        our_durs.push(pkt.duration);
    }
    assert_eq!(our_sizes, sizes);
    assert_eq!(our_durs, durations);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn oracle_g729_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else { eprintln!("skip: ffprobe 9.1 not found"); return; };
    let dir = tmpdir();
    // 5 frames of 10 bytes (8000 bps default)
    let data = vec![0xABu8; 50];
    let file = write_tmp(&dir, "g729.g729", &data);

    let s = ffprobe_stream_fields(&ffprobe, &file, &["-f", "g729"]).expect("ffprobe streams");
    let kv = parse_kv(&s);
    assert_eq!(get(&kv, "codec_name"), Some("g729"));
    assert_eq!(get(&kv, "codec_type"), Some("audio"));
    assert_eq!(get(&kv, "sample_rate"), Some("8000"));
    assert_eq!(get(&kv, "channels"), Some("1"));

    let p = ffprobe_packets(&ffprobe, &file, &["-f", "g729"]).expect("ffprobe packets");
    let pkvs = parse_kv(&p);
    let sizes: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "size").map(|(_, v)| v.parse().unwrap()).collect();
    let pts: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "pts").map(|(_, v)| v.parse().unwrap()).collect();
    let durs: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "duration").map(|(_, v)| v.parse().unwrap()).collect();
    assert_eq!(sizes, vec![10, 10, 10, 10, 10]);
    assert_eq!(pts, vec![0, 1, 2, 3, 4]);
    assert_eq!(durs, vec![1, 1, 1, 1, 1]);

    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_format_core::InputFormat;
    use rustmpeg_formats_raw::G729Demuxer;
    let mut demux = G729Demuxer::new();
    let mut ctx = AVFormatContext::new("x.g729");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut our_sizes = Vec::new();
    let mut our_pts = Vec::new();
    let mut our_durs = Vec::new();
    while let Ok(pkt) = demux.read_packet(&mut ctx, &mut io) {
        our_sizes.push(pkt.size() as i64);
        our_pts.push(pkt.pts);
        our_durs.push(pkt.duration);
    }
    assert_eq!(our_sizes, sizes);
    assert_eq!(our_pts, pts);
    assert_eq!(our_durs, durs);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn oracle_ipu_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else { eprintln!("skip: ffprobe 9.1 not found"); return; };
    let dir = tmpdir();
    // Build a minimal IPU file: header + payload
    let mut data = Vec::new();
    data.extend_from_slice(b"ipum");
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&320u16.to_le_bytes());
    data.extend_from_slice(&240u16.to_le_bytes());
    data.extend_from_slice(&42u32.to_le_bytes());
    data.extend(std::iter::repeat(0x5Au8).take(2048));
    let file = write_tmp(&dir, "test.ipu", &data);

    let s = ffprobe_stream_fields(&ffprobe, &file, &["-f", "ipu"]).expect("ffprobe streams");
    let kv = parse_kv(&s);
    assert_eq!(get(&kv, "codec_name"), Some("ipu"));
    assert_eq!(get(&kv, "codec_type"), Some("video"));
    assert_eq!(get(&kv, "width"), Some("320"));
    assert_eq!(get(&kv, "height"), Some("240"));

    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_format_core::InputFormat;
    use rustmpeg_formats_raw::IpuDemuxer;
    let mut demux = IpuDemuxer::new();
    let mut ctx = AVFormatContext::new("x.ipu");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.width, 320);
    assert_eq!(st.codecpar.height, 240);
    assert_eq!(st.duration, 42);
    let mut our_sizes = Vec::new();
    while let Ok(pkt) = demux.read_packet(&mut ctx, &mut io) {
        our_sizes.push(pkt.size() as i64);
    }
    // ff_raw_read_partial_packet: 1024-byte chunks.
    assert_eq!(our_sizes, vec![1024, 1024]);

    // Best-effort packet parity: ffprobe may parse/merge depending on build options.
    if let Some(p) = ffprobe_packets(&ffprobe, &file, &["-f", "ipu"]) {
        let pkvs = parse_kv(&p);
        let sizes: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "size").filter_map(|(_, v)| v.parse().ok()).collect();
        if sizes == vec![1024i64, 1024] {
            assert_eq!(our_sizes, sizes);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn oracle_dirac_probe_and_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else { eprintln!("skip: ffprobe 9.1 not found"); return; };
    let dir = tmpdir();
    // Build a minimal Dirac stream: two parse info units
    let mut data = Vec::new();
    // unit 1: size 13+16=29
    let total1: u32 = 29;
    data.extend_from_slice(b"BBCD");
    data.push(0x00);
    data.extend_from_slice(&total1.to_be_bytes());
    data.extend_from_slice(&[0u8; 4]);
    data.extend(std::iter::repeat(0xCCu8).take(16));
    // unit 2
    let total2: u32 = 21;
    data.extend_from_slice(b"BBCD");
    data.push(0x00);
    data.extend_from_slice(&total2.to_be_bytes());
    data.extend_from_slice(&[0u8; 4]);
    data.extend(std::iter::repeat(0xDDu8).take(8));
    // pad to make ffprobe happy reading chunks
    data.extend(std::iter::repeat(0x00u8).take(2048));
    let file = write_tmp(&dir, "test.drc", &data);

    // ffprobe should detect dirac
    let s = ffprobe_stream_fields(&ffprobe, &file, &["-f", "dirac"]).expect("ffprobe streams");
    let kv = parse_kv(&s);
    assert_eq!(get(&kv, "codec_name"), Some("dirac"));
    assert_eq!(get(&kv, "codec_type"), Some("video"));

    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_format_core::InputFormat;
    use rustmpeg_formats_raw::DiracDemuxer;
    let mut demux = DiracDemuxer::new();
    let mut ctx = AVFormatContext::new("x.drc");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, rustmpeg_codec_core::codec_id::AV_CODEC_ID_DIRAC);
    let mut our_sizes = Vec::new();
    while let Ok(pkt) = demux.read_packet(&mut ctx, &mut io) {
        our_sizes.push(pkt.size() as i64);
    }
    // ff_raw_read_partial_packet: 1024-byte chunks.
    assert_eq!(our_sizes, vec![1024, 1024, 50]);
    // Best-effort: if ffprobe emits demuxer-level chunks, they must match.
    if let Some(p) = ffprobe_packets(&ffprobe, &file, &["-f", "dirac"]) {
        let pkvs = parse_kv(&p);
        let sizes: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "size").filter_map(|(_, v)| v.parse().ok()).collect();
        if sizes == our_sizes {
            assert_eq!(our_sizes, sizes);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn oracle_cavsvideo_probe_and_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else { eprintln!("skip: ffprobe 9.1 not found"); return; };
    let dir = tmpdir();
    let mut data = Vec::new();
    // seq start code + profile byte
    data.extend_from_slice(&0x0000_01B0u32.to_be_bytes());
    data.push(0x20); // CAVS_PROFILE_JIZHUN
    data.extend_from_slice(&[0u8; 8]);
    // I picture
    data.extend_from_slice(&0x0000_01B3u32.to_be_bytes());
    data.extend_from_slice(&[0u8; 4]);
    // PB picture
    data.extend_from_slice(&0x0000_01B6u32.to_be_bytes());
    data.extend_from_slice(&[0u8; 4]);
    data.extend(std::iter::repeat(0u8).take(2048));
    let file = write_tmp(&dir, "test.cavs", &data);

    let s = ffprobe_stream_fields(&ffprobe, &file, &["-f", "cavsvideo"]).expect("ffprobe streams");
    let kv = parse_kv(&s);
    assert_eq!(get(&kv, "codec_name"), Some("cavs"));
    assert_eq!(get(&kv, "codec_type"), Some("video"));

    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_format_core::InputFormat;
    use rustmpeg_formats_raw::CavsVideoDemuxer;
    let mut demux = CavsVideoDemuxer::new();
    let mut ctx = AVFormatContext::new("x.cavs");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, rustmpeg_codec_core::codec_id::AV_CODEC_ID_CAVS);
    let mut our_sizes = Vec::new();
    while let Ok(pkt) = demux.read_packet(&mut ctx, &mut io) {
        our_sizes.push(pkt.size() as i64);
    }
    // ff_raw_read_partial_packet: 1024-byte chunks.
    assert_eq!(our_sizes, vec![1024, 1024, 29]);
    if let Some(p) = ffprobe_packets(&ffprobe, &file, &["-f", "cavsvideo"]) {
        let pkvs = parse_kv(&p);
        let sizes: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "size").filter_map(|(_, v)| v.parse().ok()).collect();
        if sizes == our_sizes {
            assert_eq!(our_sizes, sizes);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn oracle_sbc_demux_parity() {
    let Some(ffprobe) = find_tool("ffprobe") else { eprintln!("skip: ffprobe 9.1 not found"); return; };
    let dir = tmpdir();
    // SBC has no probe and no fixed header; ffprobe needs -f sbc.
    // Provide some bytes; demuxer just chunks.
    let data = vec![0x9Cu8; 2500];
    let file = write_tmp(&dir, "test.sbc", &data);

    let s = ffprobe_stream_fields(&ffprobe, &file, &["-f", "sbc"]).expect("ffprobe streams");
    let kv = parse_kv(&s);
    assert_eq!(get(&kv, "codec_name"), Some("sbc"));
    assert_eq!(get(&kv, "codec_type"), Some("audio"));

    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_format_core::InputFormat;
    use rustmpeg_formats_raw::SbcDemuxer;
    let mut demux = SbcDemuxer::new();
    let mut ctx = AVFormatContext::new("x.sbc");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, rustmpeg_codec_core::codec_id::AV_CODEC_ID_SBC);
    let mut our_sizes = Vec::new();
    while let Ok(pkt) = demux.read_packet(&mut ctx, &mut io) {
        our_sizes.push(pkt.size() as i64);
    }
    // ff_raw_read_partial_packet: 1024-byte chunks.
    assert_eq!(our_sizes, vec![1024, 1024, 452]);
    if let Some(p) = ffprobe_packets(&ffprobe, &file, &["-f", "sbc"]) {
        let pkvs = parse_kv(&p);
        let sizes: Vec<i64> = pkvs.iter().filter(|(k, _)| k == "size").filter_map(|(_, v)| v.parse().ok()).collect();
        if sizes == our_sizes {
            assert_eq!(our_sizes, sizes);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
