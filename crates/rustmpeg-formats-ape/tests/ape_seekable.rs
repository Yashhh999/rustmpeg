//! Seekability gating: `ape.c` parses the trailing tag only when
//! `pb->seekable & AVIO_SEEKABLE_NORMAL`.
//!
//! `AvioRead` has no seekability field, so [`ApeDemuxer`] carries it
//! ([`ApeDemuxer::set_seekable`]). The oracle is the system ffprobe 9.1
//! reading the same file from a file (seekable) and from stdin (pipe,
//! non-seekable):
//! * tags and tag-payload streams appear only in the file case;
//! * a pipe has no size, so `avio_size()` fails and the last packet falls
//!   back to `finalframeblocks * 8` bytes of payload.
//!
//! [`PipeIo`] mirrors `libavformat/aviobuf.c` for a stream without a seek
//! callback: `avio_size` is an error and seeks are forward-only (reading and
//! discarding), so the demuxer sees exactly what it sees over a pipe.

mod common;

use std::io::Write as _;
use std::process::{Command, Stdio};

use common::fixture_dir;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_ape::ApeDemuxer;
use rustmpeg_util::AVERROR_EOF;

fn extra_dir() -> std::path::PathBuf {
    fixture_dir().join("../ape_tag_extra")
}

fn extra_fixture(name: &str) -> Vec<u8> {
    let p = extra_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

/// AVIO without a seek callback (pipe protocol). `known_size` selects the
/// HTTP-like case where `avio_size()` answers but seeking backwards still
/// cannot.
struct PipeIo {
    inner: MemoryIo,
    known_size: bool,
}

impl PipeIo {
    fn new(data: &[u8], known_size: bool) -> Self {
        Self {
            inner: MemoryIo::from_slice(data),
            known_size,
        }
    }
}

impl AvioRead for PipeIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        self.inner.avio_read(buf)
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        self.inner.avio_read_line(buf)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let pos = self.inner.avio_tell();
        let target = match whence & !0x20000 {
            0 => offset,
            1 => pos.checked_add(offset).ok_or(-22)?,
            0x10000 => return Err(-38), // AVSEEK_SIZE, no seek callback: ENOSYS
            _ => return Err(-22),
        };
        if target < pos {
            // aviobuf.c: `if (!s->seek) return AVERROR(EPIPE);`
            return Err(-32);
        }
        // Forward seek on a non-seekable AVIO: read and discard.
        let mut left = (target - pos) as usize;
        let mut tmp = [0u8; 1024];
        while left > 0 {
            let chunk = left.min(tmp.len());
            let n = self.inner.avio_read(&mut tmp[..chunk])?;
            if n == 0 {
                return Err(AVERROR_EOF);
            }
            left -= n;
        }
        Ok(target)
    }

    fn avio_tell(&mut self) -> i64 {
        self.inner.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        if self.known_size {
            self.inner.avio_size()
        } else {
            -38 // AVERROR(ENOSYS), like the pipe protocol
        }
    }

    fn avio_eof(&self) -> bool {
        self.inner.avio_eof()
    }
}

fn system_tool(name: &str) -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os(name.to_uppercase()) {
        return Some(p);
    }
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(&exe);
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            return Some(c.into_os_string());
        }
    }
    None
}

/// ffprobe 9.1 fed through a pipe (`-` with stdin piped): format tags and
/// packet records exactly as the CLI prints them.
#[allow(clippy::type_complexity)]
fn ffprobe_stdin(data: &[u8]) -> Option<(Vec<String>, Vec<(i64, i64, usize, i64)>)> {
    let ffprobe = system_tool("ffprobe")?;
    let mut child = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "packet=pts,dts,size,duration:format_tags",
            "-of",
            "default",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run ffprobe");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        // ffprobe may stop reading early; the fixtures fit in the pipe
        // buffer, so this cannot deadlock.
        let _ = stdin.write_all(data);
    }
    let out = child.wait_with_output().expect("wait ffprobe");
    assert!(
        out.status.success(),
        "ffprobe over stdin failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut tags = Vec::new();
    let mut packets = Vec::new();
    let mut cur: Option<(i64, i64, usize, i64)> = None;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some(rest) = line.strip_prefix("TAG:") {
            tags.push(rest.to_string());
        } else if line == "[PACKET]" {
            cur = Some((0, 0, 0, 0));
        } else if line == "[/PACKET]" {
            if let Some(p) = cur.take() {
                packets.push(p);
            }
        } else if let Some(p) = cur.as_mut() {
            let (field, value) = line.split_once('=').expect("packet field");
            match field {
                "pts" => p.0 = value.parse().expect("pts"),
                "dts" => p.1 = value.parse().expect("dts"),
                "size" => p.2 = value.parse().expect("size"),
                "duration" => p.3 = value.parse().expect("duration"),
                _ => {}
            }
        }
    }
    Some((tags, packets))
}

#[test]
fn seekability_flag_gates_tag_parsing() {
    let data = extra_fixture("cover_png.ape");
    for seekable in [true, false] {
        let mut demux = ApeDemuxer::new();
        demux.set_seekable(seekable);
        assert_eq!(demux.seekable(), seekable);
        let mut ctx = AVFormatContext::new("cover_png.ape");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        if seekable {
            assert_eq!(demux.apetag_start(), 216, "tag parsed");
            assert_eq!(demux.tags(), &[("Artist".to_string(), "Someone".to_string())]);
            assert_eq!(ctx.streams.len(), 2, "attached picture stream");
        } else {
            assert_eq!(demux.apetag_start(), 0, "tag skipped");
            assert!(demux.tags().is_empty());
            assert!(ctx.metadata.is_none());
            assert_eq!(ctx.streams.len(), 1, "no tag-payload stream");
        }
        // The audio stream is identical either way.
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 44100);
        assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 1);
    }
}

#[test]
fn pipe_input_matches_ffprobe_stdin() {
    for name in ["cover_png.ape", "tag_header.ape", "multi_tag.ape"] {
        let data = extra_fixture(name);
        let mut demux = ApeDemuxer::new();
        demux.set_seekable(false);
        let mut ctx = AVFormatContext::new(name);
        let mut io = PipeIo::new(&data, false);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{name}: read_header {e}"));
        assert!(demux.tags().is_empty(), "{name}: no tags over a pipe");
        assert_eq!(ctx.streams.len(), 1, "{name}: audio stream only");

        let mut got = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => got.push((p.pts, p.dts, p.size(), p.duration)),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "{name}: clean EOF");
                    break;
                }
            }
        }

        // Recorded with `type file.ape | ffprobe -` on FFmpeg 9.1: no size,
        // so the last packet is `finalframeblocks * 8` payload bytes.
        // Tuples are (pts, dts, size, duration).
        let expected: &[(i64, i64, usize, i64)] = match name {
            "cover_png.ape" | "tag_header.ape" => &[(0, 0, 168, 20)],
            "multi_tag.ape" => &[
                (0, 0, 116, 20),
                (20, 20, 116, 20),
                (40, 40, 116, 20),
                (60, 60, 168, 20),
            ],
            _ => unreachable!(),
        };
        assert_eq!(got, expected, "{name}: ffprobe-over-pipe packet records");

        if let Some((tags, want)) = ffprobe_stdin(&data) {
            assert!(tags.is_empty(), "{name}: ffprobe over a pipe has no tags");
            assert_eq!(got, want, "{name}: live ffprobe over a pipe");
        } else {
            eprintln!("ffprobe not found; skipping live stdin oracle");
        }
    }
}

#[test]
fn known_size_stream_trap_without_the_gate() {
    // HTTP-like input: avio_size() answers but backward seeks are impossible.
    let data = extra_fixture("tag_header.ape");

    // With the flag cleared, the trailer tag is skipped and the stream stays
    // usable (forward seeks are the only ones read_packet needs).
    let mut demux = ApeDemuxer::new();
    demux.set_seekable(false);
    let mut ctx = AVFormatContext::new("tag_header.ape");
    let mut io = PipeIo::new(&data, true);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert!(demux.tags().is_empty());
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.size(), 204, "final size from the known file size");

    // Leaving the default (seekable) on such an IO triggers exactly the
    // trap the C guard prevents: ff_ape_parse_tag forward-seeks to the
    // footer by reading the stream, the seek back to the items fails
    // (avio_seek's error is ignored, as in C), and the field read that
    // follows starts at EOF and returns AVERROR_EOF. The stream is left at
    // EOF, so the packet read reports EOF instead of the first frame.
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("tag_header.ape");
    let mut io = PipeIo::new(&data, true);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert!(demux.tags().is_empty(), "fields unreachable after failed rewind");
    assert_eq!(io.avio_tell(), data.len() as i64, "stream consumed");
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).err(),
        Some(AVERROR_EOF),
        "EOF latched by the failed rewind"
    );
}
