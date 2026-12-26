//! Oracle tests for the textformat writer ports
//! (`fftools/textformat/tw_stdout.c`, `tw_buffer.c`, `tw_avio.c`).
//!
//! Observable oracle: system ffprobe 9.1 stdout is byte-identical to
//! rustmpeg-ffprobe for the same argv (stdout writer path), and `-o` file
//! content is byte-identical (avio/file writer path).

use std::path::{Path, PathBuf};
use std::process::Command;

fn oracle_ffprobe() -> Option<PathBuf> {
    let our = std::fs::canonicalize(our_ffprobe()).ok();
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            if std::fs::canonicalize(&cand).ok() == our {
                continue;
            }
            let Ok(out) = Command::new(&cand).arg("-version").output() else {
                continue;
            };
            if !out.status.success() {
                continue;
            }
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("rustmpeg") {
                continue;
            }
            return Some(cand);
        }
    }
    None
}

fn our_ffprobe() -> &'static str {
    env!("CARGO_BIN_EXE_ffprobe")
}

fn scratch_dir(name: &str) -> PathBuf {
    let base = std::env::temp_dir().join("rustmpeg-cli-textwriter");
    let dir = base.join(format!("{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(exe: &Path, args: &[&str]) -> std::process::Output {
    Command::new(exe)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()))
}

fn write_wav(path: &Path, samples: &[i16], rate: u32) {
    let data_len = (samples.len() * 2) as u32;
    let encoder = b"Lavf63.16.100\0";
    let mut list = Vec::new();
    list.extend_from_slice(b"INFO");
    list.extend_from_slice(b"ISFT");
    list.extend_from_slice(&(encoder.len() as u32).to_le_bytes());
    list.extend_from_slice(encoder);
    if encoder.len() % 2 == 1 {
        list.push(0);
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len + 8 + list.len() as u32).to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&s.to_le_bytes());
    }
    b.extend_from_slice(b"LIST");
    b.extend_from_slice(&(list.len() as u32).to_le_bytes());
    b.extend_from_slice(&list);
    std::fs::write(path, b).unwrap();
}

fn compare_stdout(oracle: &Path, args: &[&str]) {
    let o = run(Path::new(our_ffprobe()), args);
    let r = run(oracle, args);
    assert_eq!(
        o.status.code(),
        r.status.code(),
        "exit status differs for {args:?}: ours {:?} oracle {:?}\nours stderr: {}\noracle stderr: {}",
        o.status.code(),
        r.status.code(),
        String::from_utf8_lossy(&o.stderr),
        String::from_utf8_lossy(&r.stderr),
    );
    assert_eq!(o.stdout, r.stdout, "stdout differs for {args:?}");
}

#[test]
fn stdout_writer_path_matches_oracle_for_default_json_xml_csv_flat() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("stdout");
    let input = dir.join("in.wav");
    write_wav(&input, &[0i16, 100, -100, 200, -200, 300, 400, -400], 8000);
    let inp = input.to_str().unwrap();

    compare_stdout(&oracle, &["-hide_banner", "-show_format", "-show_streams", inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "json", "-show_format", "-show_streams", inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "xml", "-show_format", "-show_streams", inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "csv", "-show_format", "-show_streams", inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "flat", "-show_format", "-show_streams", inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "compact", "-show_format", "-show_streams", inp]);
    compare_stdout(&oracle, &["-hide_banner", "-of", "ini", "-show_format", "-show_streams", inp]);
}

#[test]
fn avio_file_writer_path_matches_oracle_byte_identical() {
    let Some(oracle) = oracle_ffprobe() else {
        eprintln!("system ffprobe not found; skipping oracle test");
        return;
    };
    let dir = scratch_dir("file");
    let input = dir.join("in.wav");
    write_wav(&input, &[1i16, 2, 3, 4, 5, 6, 7, 8], 44100);
    let inp = input.to_str().unwrap();

    for (name, fmt_args) in [
        ("default", vec!["-hide_banner", "-show_format", "-show_streams"]),
        ("json", vec!["-hide_banner", "-of", "json", "-show_format", "-show_streams"]),
        ("xml", vec!["-hide_banner", "-of", "xml", "-show_format", "-show_streams"]),
    ] {
        let ours_file = dir.join(format!("ours-{name}.txt"));
        let oracle_file = dir.join(format!("oracle-{name}.txt"));
        let mut ours_args = fmt_args.clone();
        ours_args.push("-o");
        ours_args.push(ours_file.to_str().unwrap());
        ours_args.push(inp);
        let mut oracle_args = fmt_args;
        oracle_args.push("-o");
        oracle_args.push(oracle_file.to_str().unwrap());
        oracle_args.push(inp);

        let o = run(Path::new(our_ffprobe()), &ours_args);
        let r = run(&oracle, &oracle_args);
        assert_eq!(o.status.code(), r.status.code(), "exit differs for {name}");
        assert!(o.stdout.is_empty(), "stdout should be empty with -o for {name}");
        let ours = std::fs::read(&ours_file).unwrap();
        let reference = std::fs::read(&oracle_file).unwrap();
        assert_eq!(ours, reference, "-o file content differs for {name}");
    }
}

#[test]
fn buffer_writer_api_matches_c_semantics() {
    use rustmpeg_cli::avtextwriter::{
        avtextwriter_create_buffer, avtextwriter_create_buffer_with, avtextwriter_create_file,
        avtextwriter_create_stdout, avtextwriter_context_open, WriterKind, WRITER_NAME_AVIO,
        WRITER_NAME_BUFFER, WRITER_NAME_STDOUT,
    };

    // stdout writer
    let mut w = avtextwriter_create_stdout();
    assert_eq!(w.kind(), WriterKind::Stdout);
    assert_eq!(w.name, WRITER_NAME_STDOUT);
    // (don't actually print in tests except maybe not harmful; but avoid noisy output)
    // exercise the API surface without asserting stdout capture
    let _ = w.kind();

    // buffer writer: put_str / w8 / vprintf accumulate into AVBPrint-like string
    let mut w = avtextwriter_create_buffer();
    assert_eq!(w.kind(), WriterKind::Buffer);
    assert_eq!(w.name, WRITER_NAME_BUFFER);
    w.writer_put_str("hello");
    w.writer_w8(b' ');
    w.writer_vprintf(format_args!("{} {}", "world", 42));
    assert_eq!(w.buffer(), Some("hello world 42"));
    let s = w.into_buffer().unwrap();
    assert_eq!(s, "hello world 42");

    // preloaded buffer
    let mut w = avtextwriter_create_buffer_with(String::from("prefix:"));
    w.writer_put_str("value");
    assert_eq!(w.into_buffer().unwrap(), "prefix:value");

    // context_open selects the named writer (avio has no default open)
    let w = avtextwriter_context_open(WRITER_NAME_STDOUT).unwrap();
    assert_eq!(w.kind(), WriterKind::Stdout);
    let w = avtextwriter_context_open(WRITER_NAME_BUFFER).unwrap();
    assert_eq!(w.kind(), WriterKind::Buffer);
    assert!(avtextwriter_context_open(WRITER_NAME_AVIO).is_none());
    assert!(avtextwriter_context_open("nope").is_none());

    // file writer: empty filename => AVERROR(EINVAL) (-22)
    let err = match avtextwriter_create_file("") {
        Ok(_) => panic!("expected EINVAL for empty filename"),
        Err(e) => e,
    };
    assert_eq!(err, -22);

    // file writer: writes and closes
    let dir = scratch_dir("bufapi");
    let path = dir.join("out.txt");
    let mut w = avtextwriter_create_file(path.to_str().unwrap()).unwrap();
    assert_eq!(w.kind(), WriterKind::Avio);
    assert_eq!(w.name, WRITER_NAME_AVIO);
    w.writer_put_str("line1\n");
    w.writer_w8(b'2');
    w.writer_vprintf(format_args!("\n{}", 3));
    let ret = w.close();
    assert_eq!(ret, 0);
    let got = std::fs::read_to_string(&path).unwrap();
    assert_eq!(got, "line1\n2\n3");
}