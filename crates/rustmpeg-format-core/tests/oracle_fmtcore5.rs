//! Oracle tests for the fifth wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `sauce.c`, `data_uri.c` and `s337m.c` (plus the
//! `spdif.c` byte-swap helper it uses).
//!
//! Expected values follow the unmodified release/9.1 C sources. Where the
//! behavior is observable from the CLI, the tests also run the installed
//! FFmpeg 9.1 tools (`ffprobe`) and compare the reported metadata, probe
//! score and codec name against the Rust port.

use std::process::Command;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DOLBY_E;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::data_uri::{DataContext, data_open, data_read};
use rustmpeg_format_core::format::media_type;
use rustmpeg_format_core::s337m::{
    MARKER_16LE, MARKER_20LE, MARKER_24LE, S337mDemuxer, bswap_buf24, ff_spdif_bswap_buf16,
    is_16le_marker, is_20le_marker, is_24le_marker, is_le_marker, s337m_get_offset_and_codec,
    s337m_probe, s337m_read_packet,
};
use rustmpeg_format_core::sauce::ff_sauce_read;
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};
use rustmpeg_util::opt::{AVDictionary, av_dict_get};

// ===========================================================================
// helpers
// ===========================================================================

/// Locate a system tool, skipping this workspace's own CLI shims.
fn system_tool(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains(&format!("{name} version")) && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_fmtcore5_{}_{}",
        name,
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Metadata value for `key`.
fn meta(d: Option<&AVDictionary>, key: &str) -> Option<String> {
    av_dict_get(d, key, None, 0).and_then(|e| e.value.clone())
}

/// All metadata pairs, sorted.
fn sorted_pairs(d: Option<&AVDictionary>) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = d
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// Parse `TAG:key=value` lines from ffprobe output.
fn probe_tags(stdout: &[u8]) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = String::from_utf8_lossy(stdout)
        .replace("\r\n", "\n")
        .lines()
        .filter_map(|l| l.strip_prefix("TAG:"))
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, s)| (k.to_string(), s.to_string()))
        .collect();
    v.sort();
    v
}

// ===========================================================================
// sauce.c
// ===========================================================================

const SAUCE_TITLE: usize = 7;
const SAUCE_ARTIST: usize = 42;
const SAUCE_PUBLISHER: usize = 62;
const SAUCE_DATE: usize = 82;
const SAUCE_DATATYPE: usize = 94;
const SAUCE_FILETYPE: usize = 95;
const SAUCE_T1: usize = 96;
const SAUCE_T2: usize = 98;
const SAUCE_COMMENTS: usize = 100;
const SAUCE_ENCODER: usize = 106;

/// The 128-byte SAUCE trailer (`SAUCE00` + fixed fields).
#[allow(clippy::too_many_arguments)]
fn sauce_block(
    title: &str,
    artist: &str,
    publisher: &str,
    date: &str,
    encoder: &str,
    datatype: u8,
    filetype: u8,
    t1: u16,
    t2: u16,
    nb_comments: u8,
) -> Vec<u8> {
    let mut s = vec![0u8; 128];
    s[..7].copy_from_slice(b"SAUCE00");
    s[SAUCE_TITLE..SAUCE_TITLE + title.len()].copy_from_slice(title.as_bytes());
    s[SAUCE_ARTIST..SAUCE_ARTIST + artist.len()].copy_from_slice(artist.as_bytes());
    s[SAUCE_PUBLISHER..SAUCE_PUBLISHER + publisher.len()].copy_from_slice(publisher.as_bytes());
    s[SAUCE_DATE..SAUCE_DATE + date.len()].copy_from_slice(date.as_bytes());
    s[SAUCE_DATATYPE] = datatype;
    s[SAUCE_FILETYPE] = filetype;
    s[SAUCE_T1..SAUCE_T1 + 2].copy_from_slice(&t1.to_le_bytes());
    s[SAUCE_T2..SAUCE_T2 + 2].copy_from_slice(&t2.to_le_bytes());
    s[SAUCE_COMMENTS] = nb_comments;
    s[SAUCE_ENCODER..SAUCE_ENCODER + encoder.len()].copy_from_slice(encoder.as_bytes());
    s
}

/// Run `ff_sauce_read` over `file` with one stream; returns
/// `(ret, fsize, got_width, width, height, context)`.
fn run_sauce(
    file: &[u8],
    fsize_in: u64,
    get_height: bool,
    with_stream: bool,
) -> (i32, u64, i32, i32, i32, AVFormatContext) {
    let mut ctx = AVFormatContext::new("t");
    if with_stream {
        ctx.new_stream();
    }
    let mut io = MemoryIo::from_slice(file);
    let mut fsize = fsize_in;
    let mut got_width = 0;
    let ret = ff_sauce_read(
        &mut ctx,
        &mut io,
        &mut fsize,
        Some(&mut got_width),
        get_height,
    );
    let (width, height) = match ctx.streams.first() {
        Some(st) => (st.codecpar.width, st.codecpar.height),
        None => (0, 0),
    };
    (ret, fsize, got_width, width, height, ctx)
}

#[test]
fn sauce_metadata_and_dimensions_match_c() {
    let block = sauce_block(
        "Title",
        "Artist",
        "Publisher",
        "2026",
        "Encoder",
        1,
        1,
        10,
        3,
        0,
    );
    let mut file = vec![0xAAu8; 100];
    file.extend_from_slice(&block);

    let (ret, fsize, got_width, width, height, ctx) =
        run_sauce(&file, file.len() as u64, true, true);
    assert_eq!(ret, 0);
    assert_eq!(fsize, 100);
    assert_eq!(got_width, 1);
    // datatype 1 / filetype 1: t1 << 3, t2 << 4.
    assert_eq!(width, 80);
    assert_eq!(height, 48);
    assert_eq!(
        meta(ctx.metadata.as_ref(), "title").as_deref(),
        Some("Title")
    );
    assert_eq!(
        meta(ctx.metadata.as_ref(), "artist").as_deref(),
        Some("Artist")
    );
    assert_eq!(
        meta(ctx.metadata.as_ref(), "publisher").as_deref(),
        Some("Publisher")
    );
    assert_eq!(meta(ctx.metadata.as_ref(), "date").as_deref(), Some("2026"));
    assert_eq!(
        meta(ctx.metadata.as_ref(), "encoder").as_deref(),
        Some("Encoder")
    );
}

#[test]
fn sauce_width_rules_match_c() {
    // (datatype, filetype, t1, t2, get_height) -> (got_width, width, height)
    let cases: &[(u8, u8, u16, u16, bool, i32, i32, i32)] = &[
        // datatype 1, filetype 2 (<= 2): t1 << 3
        (1, 2, 7, 5, true, 1, 56, 80),
        // datatype 1, filetype 3: no width branch
        (1, 3, 7, 5, true, 0, 0, 0),
        // datatype 5, filetype 255: t1 << 3
        (5, 255, 7, 5, true, 1, 56, 80),
        // datatype 6: t1 << 3
        (6, 1, 7, 5, true, 1, 56, 80),
        // datatype 5, other filetype: filetype << 4
        (5, 3, 7, 5, true, 1, 48, 80),
        // datatype 5, filetype 1: t1 << 4
        (5, 1, 7, 5, true, 1, 112, 80),
        // datatype 2: nothing
        (2, 1, 7, 5, true, 0, 0, 0),
        // filetype 0: nothing
        (1, 0, 7, 5, true, 0, 0, 0),
        // t1 == 0: width not set, got_width not set, but height still applies
        (1, 1, 0, 5, true, 0, 0, 80),
        // get_height == 0: height untouched
        (1, 1, 7, 5, false, 1, 56, 0),
        // t2 == 0: height untouched
        (1, 1, 7, 0, true, 1, 56, 0),
    ];
    for &(datatype, filetype, t1, t2, get_height, exp_gw, exp_w, exp_h) in cases {
        let mut file = vec![0u8; 10];
        file.extend_from_slice(&sauce_block(
            "", "", "", "", "", datatype, filetype, t1, t2, 0,
        ));
        let (ret, _, got_width, width, height, _) =
            run_sauce(&file, file.len() as u64, get_height, true);
        assert_eq!(ret, 0);
        assert_eq!(
            (got_width, width, height),
            (exp_gw, exp_w, exp_h),
            "datatype {datatype} filetype {filetype} t1 {t1} t2 {t2} get_height {get_height}"
        );
    }
}

#[test]
fn sauce_comments_match_c() {
    let mut file = vec![0x11u8; 50];
    file.extend_from_slice(b"COMNT");
    let line_a = vec![b'A'; 64];
    let line_b = vec![b'B'; 64];
    file.extend_from_slice(&line_a);
    file.extend_from_slice(&line_b);
    file.extend_from_slice(&sauce_block("", "", "", "", "", 0, 0, 0, 0, 2));

    let (ret, fsize, _, _, _, ctx) = run_sauce(&file, file.len() as u64, false, true);
    assert_eq!(ret, 0);
    // 128 (SAUCE) + 5 (COMNT) + 2 * 64 (comment lines).
    assert_eq!(fsize, 50);
    let expected = format!("{}\n{}\n", "A".repeat(64), "B".repeat(64));
    assert_eq!(
        meta(ctx.metadata.as_ref(), "comment").as_deref(),
        Some(expected.as_str())
    );

    // A wrong comment magic leaves the metadata (and fsize) at the -128 value.
    let mut file2 = vec![0x11u8; 50];
    file2.extend_from_slice(b"XOMNT");
    file2.extend_from_slice(&[0u8; 128]);
    file2.extend_from_slice(&sauce_block("", "", "", "", "", 0, 0, 0, 0, 2));
    let (ret, fsize, _, _, _, ctx) = run_sauce(&file2, file2.len() as u64, false, true);
    assert_eq!(ret, 0);
    assert_eq!(fsize, file2.len() as u64 - 128);
    assert!(meta(ctx.metadata.as_ref(), "comment").is_none());
}

#[test]
fn sauce_strings_match_c_string_semantics() {
    let mut block = sauce_block("AB", "", "", "", "", 0, 0, 0, 0, 0);
    // Embedded NUL: the C string ends there.
    block[SAUCE_TITLE + 2] = 0;
    block[SAUCE_TITLE + 3] = b'C';
    // Empty first byte: no dictionary entry at all.
    block[SAUCE_ARTIST] = 0;
    let mut file = vec![0u8; 20];
    file.extend_from_slice(&block);

    let (ret, _, _, _, _, ctx) = run_sauce(&file, file.len() as u64, false, true);
    assert_eq!(ret, 0);
    assert_eq!(meta(ctx.metadata.as_ref(), "title").as_deref(), Some("AB"));
    assert!(meta(ctx.metadata.as_ref(), "artist").is_none());
    assert!(meta(ctx.metadata.as_ref(), "publisher").is_none());
}

#[test]
fn sauce_errors_match_c() {
    // Shorter than the 128-byte trailer.
    let short = vec![0u8; 127];
    let (ret, fsize, _, _, _, _) = run_sauce(&short, 127, false, true);
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(fsize, 127);

    // No SAUCE magic.
    let mut file = vec![0u8; 200];
    file[200 - 128] = b'X';
    let (ret, _, _, _, _, _) = run_sauce(&file, file.len() as u64, false, true);
    assert_eq!(ret, -1);

    // SAUCE01 is not SAUCE00.
    let mut file = vec![0u8; 200];
    file[200 - 128..200 - 128 + 7].copy_from_slice(b"SAUCE01");
    let (ret, _, _, _, _, _) = run_sauce(&file, file.len() as u64, false, true);
    assert_eq!(ret, -1);

    // fsize is unsigned in C: the subtraction wraps.
    let block = sauce_block("", "", "", "", "", 0, 0, 0, 0, 0);
    let mut file = vec![0u8; 10];
    file.extend_from_slice(&block);
    let (ret, fsize, _, _, _, _) = run_sauce(&file, 0, false, true);
    assert_eq!(ret, 0);
    assert_eq!(fsize, 0u64.wrapping_sub(128));

    // got_width == NULL: streams are never touched, even with none present.
    let mut ctx = AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&file);
    let mut fsize = file.len() as u64;
    assert_eq!(
        ff_sauce_read(&mut ctx, &mut io, &mut fsize, None, true),
        0
    );
    assert!(ctx.streams.is_empty());
}

#[test]
fn sauce_cli_ffprobe_matches_c() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        return;
    };
    let block = sauce_block(
        "Hello Title",
        "An Artist",
        "Pub",
        "20260101",
        "Enc",
        1,
        1,
        10,
        3,
        0,
    );
    let mut file = vec![b'X'; 200];
    file.extend_from_slice(&block);

    let path = temp_dir("sauce").join("sauce_test.ans");
    std::fs::write(&path, &file).unwrap();

    // Rust port over the same file.
    let (ret, _, got_width, width, _, ctx) = run_sauce(&file, file.len() as u64, false, true);
    assert_eq!(ret, 0);
    assert_eq!(got_width, 1);
    assert_eq!(width, 80);

    // ffprobe -f bin: bintext_read_header() calls ff_sauce_read().
    let out = Command::new(&ffprobe)
        .args(["-v", "quiet", "-f", "bin", "-show_entries", "format_tags"])
        .arg(&path)
        .output()
        .expect("run ffprobe");
    assert_eq!(
        probe_tags(&out.stdout),
        sorted_pairs(ctx.metadata.as_ref()),
        "ffprobe tags: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert_eq!(
        probe_tags(&out.stdout),
        vec![
            ("artist".to_string(), "An Artist".to_string()),
            ("date".to_string(), "20260101".to_string()),
            ("encoder".to_string(), "Enc".to_string()),
            ("publisher".to_string(), "Pub".to_string()),
            ("title".to_string(), "Hello Title".to_string()),
        ]
    );
}

// ===========================================================================
// data_uri.c
// ===========================================================================

#[test]
fn data_open_plain_and_base64_matches_c() {
    // Plain payload: no percent-decoding in the data protocol.
    let mut dc = data_open("data:text/plain,hello%20world").unwrap();
    assert_eq!(dc.data(), b"hello%20world");
    let mut buf = [0u8; 5];
    assert_eq!(data_read(&mut dc, &mut buf), 5);
    assert_eq!(&buf, b"hello");
    assert_eq!(data_read(&mut dc, &mut buf), 5);
    assert_eq!(&buf, b"%20wo");
    assert_eq!(data_read(&mut dc, &mut buf), 3);
    assert_eq!(&buf[..3], b"rld");
    // data_read returns AVERROR_EOF, not 0.
    assert_eq!(data_read(&mut dc, &mut buf), AVERROR_EOF);

    // Base64 payload.
    let dc = data_open("data:application/octet-stream;BASE64,QUJD").unwrap();
    assert_eq!(dc.data(), b"ABC");

    // av_strncasecmp prefix semantics: "base" matches "base64"...
    let dc = data_open("data:a/b;base,QUJD").unwrap();
    assert_eq!(dc.data(), b"ABC");
    // ...but a 7-character option does not.
    let dc = data_open("data:a/b;base64x,QUJD").unwrap();
    assert_eq!(dc.data(), b"QUJD");
    // Ignored option.
    let dc = data_open("data:a/b;charset=utf-8,xy").unwrap();
    assert_eq!(dc.data(), b"xy");
    // A trailing ';' before the comma is parsed as an empty ignored option.
    let dc = data_open("data:a/b;base64;,QUJD").unwrap();
    assert_eq!(dc.data(), b"ABC");

    // av_strstart() failure is ignored: the whole string is parsed.
    let dc = data_open("text/plain,hi").unwrap();
    assert_eq!(dc.data(), b"hi");

    // strlen() semantics: the payload ends at the first NUL.
    let dc = data_open("data:a/b,ab\u{0}cd").unwrap();
    assert_eq!(dc.data(), b"ab");

    // Empty payload.
    let mut dc = data_open("data:,").unwrap();
    assert_eq!(dc.data(), b"");
    let mut buf = [0u8; 4];
    assert_eq!(data_read(&mut dc, &mut buf), AVERROR_EOF);
}

#[test]
fn data_open_errors_match_c() {
    // No ',' delimiter.
    assert_eq!(data_open("data:audio/wav").unwrap_err(), averror(22));
    // First option without '/'.
    assert_eq!(data_open("data:foo;base64,QUJD").unwrap_err(), averror(22));
    assert_eq!(data_open("data:;base64,QUJD").unwrap_err(), averror(22));
    // Invalid base64: av_base64_decode's AVERROR_INVALIDDATA is returned.
    assert_eq!(
        data_open("data:a/b;base64,!!!!").unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn data_avio_adapter_matches_c() {
    let mut dc = data_open("data:a/b,abcdef").unwrap();
    let mut buf = [0u8; 4];
    assert_eq!(dc.avio_read(&mut buf).unwrap(), 4);
    assert_eq!(&buf, b"abcd");
    assert_eq!(dc.avio_read(&mut buf).unwrap(), 2);
    assert_eq!(&buf[..2], b"ef");
    // AVIO adapter contract: EOF reads return 0 bytes.
    assert_eq!(dc.avio_read(&mut buf).unwrap(), 0);
    assert!(dc.avio_eof());
    assert_eq!(dc.avio_tell(), 6);
    // No seek callback in the data protocol.
    assert_eq!(dc.avio_seek(0, 0), Err(averror(38)));
    assert_eq!(dc.avio_size(), i64::from(averror(38)));

    let mut dc = data_open("data:a/b,line1\nline2").unwrap();
    let mut lb = [0u8; 64];
    let n = dc.avio_read_line(&mut lb).unwrap();
    assert_eq!(&lb[..n], b"line1\n");
    let n = dc.avio_read_line(&mut lb).unwrap();
    assert_eq!(&lb[..n], b"line2");
}

#[test]
fn data_uri_cli_ffprobe_matches_c() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        return;
    };
    // 52-byte WAV: RIFF/WAVE, fmt PCM 8 kHz mono s16, 8 payload bytes.
    let wav_b64 = "UklGRiwAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQgAAAABAgMEBQYHCA==";
    let uri = format!("data:audio/wav;base64,{wav_b64}");

    // Rust port decodes the same payload the CLI consumes.
    let dc: DataContext = data_open(&uri).unwrap();
    assert!(dc.data().starts_with(b"RIFF"));
    assert_eq!(dc.data().len(), 52);

    let out = Command::new(&ffprobe)
        .args(["-v", "quiet", "-show_entries", "format=format_name"])
        .arg(&uri)
        .output()
        .expect("run ffprobe");
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("format_name=wav"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );

    // Invalid content type: both reject it.
    let bad = "data:foo;base64,QUJD";
    assert_eq!(data_open(bad).unwrap_err(), averror(22));
    let out = Command::new(&ffprobe).arg("-v").arg("quiet").arg(bad).output().unwrap();
    assert!(!out.status.success());

    // Invalid base64: both reject it.
    let bad = "data:audio/wav;base64,!!!!";
    assert_eq!(data_open(bad).unwrap_err(), AVERROR_INVALIDDATA);
    let out = Command::new(&ffprobe).arg("-v").arg("quiet").arg(bad).output().unwrap();
    assert!(!out.status.success());
}

// ===========================================================================
// s337m.c / spdif.c
// ===========================================================================

const OFFSET_16: usize = 7664; // (1920 - 4) * 4
const OFFSET_20_24: usize = 11496; // (1920 - 4) * 6

/// One 16-bit SMPTE 337M burst: marker, data_type/data_size, payload.
fn burst16(data_type: u16, data_size: u16, payload: &[u8]) -> Vec<u8> {
    let mut b = vec![0x72, 0xF8, 0x1F, 0x4E];
    b.extend_from_slice(&data_type.to_le_bytes());
    b.extend_from_slice(&data_size.to_le_bytes());
    b.extend_from_slice(payload);
    b
}

/// One 24-bit SMPTE 337M burst.
fn burst24(data_type: u32, data_size: u32, payload: &[u8]) -> Vec<u8> {
    let mut b = vec![0x72, 0xF8, 0x96, 0x1F, 0x4E, 0xA5];
    b.extend_from_slice(&data_type.to_le_bytes()[..3]);
    b.extend_from_slice(&data_size.to_le_bytes()[..3]);
    b.extend_from_slice(payload);
    b
}

#[test]
fn marker_predicates_match_c() {
    assert!(is_16le_marker(0x72F81F4E));
    assert!(is_le_marker(0x72F81F4E));
    assert!(!is_20le_marker(0x72F81F4E));
    assert!(!is_24le_marker(0x72F81F4E));
    assert!(!is_le_marker(0));

    assert!(is_20le_marker(0x20876FF0E154));
    assert!(is_le_marker(0x20876FF0E154));
    // The mask ignores the top nibble of the first byte and the low nibble
    // of the fourth byte.
    assert!(is_20le_marker(0x2F876FFFE154));
    assert!(!is_20le_marker(0x20876FF0E155));

    assert!(is_24le_marker(0x72F8961F4EA5));
    assert!(is_le_marker(0x72F8961F4EA5));
    // Higher bits beyond the 48-bit mask are ignored.
    assert!(is_24le_marker(0xFFFF72F8961F4EA5));
    assert!(!is_24le_marker(0x72F8961F4EA4));
}

#[test]
fn get_offset_and_codec_matches_c() {
    let mut offset = 0;
    let mut codec = 0;

    // 16-bit, 1920 words.
    assert_eq!(
        s337m_get_offset_and_codec(
            MARKER_16LE,
            0x1C,
            3648 * 16,
            &mut offset,
            Some(&mut codec)
        ),
        0
    );
    assert_eq!(offset, OFFSET_16 as i32);
    assert_eq!(codec, AV_CODEC_ID_DOLBY_E);

    // 16-bit: the other data sizes.
    for (words, expected) in [(3644, 7992), (3640, 7984), (3040, 6388)] {
        let mut offset = 0;
        assert_eq!(
            s337m_get_offset_and_codec(
                MARKER_16LE,
                0x1C,
                words * 16,
                &mut offset,
                None
            ),
            0
        );
        assert_eq!(offset, expected);
    }

    // 20-bit: data_type/data_size are shifted first.
    let mut offset = 0;
    let mut codec = 0;
    assert_eq!(
        s337m_get_offset_and_codec(
            MARKER_20LE,
            0x1C00,
            3648 * 20 * 16,
            &mut offset,
            Some(&mut codec)
        ),
        0
    );
    assert_eq!(offset, OFFSET_20_24 as i32);
    assert_eq!(codec, AV_CODEC_ID_DOLBY_E);

    // 24-bit: only data_type is shifted.
    let mut offset = 0;
    assert_eq!(
        s337m_get_offset_and_codec(MARKER_24LE, 0x1C00, 3648 * 24, &mut offset, None),
        0
    );
    assert_eq!(offset, OFFSET_20_24 as i32);

    // Wrong data type: PATCHWELCOME, codec untouched.
    let mut offset = 0;
    let mut codec = 0x1234;
    assert_eq!(
        s337m_get_offset_and_codec(MARKER_16LE, 0x1D, 3648 * 16, &mut offset, Some(&mut codec)),
        AVERROR_PATCHWELCOME
    );
    assert_eq!(codec, 0x1234);

    // Unknown data size: PATCHWELCOME.
    let mut offset = 0;
    assert_eq!(
        s337m_get_offset_and_codec(MARKER_16LE, 0x1C, 12345, &mut offset, None),
        AVERROR_PATCHWELCOME
    );
}

#[test]
fn probe_matches_c() {
    let payload = vec![0u8; OFFSET_16];
    let one = burst16(0x001C, (3648 * 16) as u16, &payload);
    assert_eq!(one.len(), 8 + OFFSET_16);

    // Four bursts: markers[0] == 4, 4 > 3 and 16 > 12 -> 51.
    let four: Vec<u8> = one.iter().copied().cycle().take(one.len() * 4).collect();
    assert_eq!(s337m_probe(&four), 51);

    // Three bursts are not enough (`markers[max] > 3`).
    let three: Vec<u8> = one.iter().copied().cycle().take(one.len() * 3).collect();
    assert_eq!(s337m_probe(&three), 0);

    // Four 16-bit + four 24-bit: the dominant type is only half of all
    // markers, `markers[max] * 4 > sum * 3` fails.
    let p24 = vec![0u8; OFFSET_20_24];
    let one24 = burst24(0x1C00, 3648 * 24, &p24);
    let mut mixed = Vec::new();
    for _ in 0..4 {
        mixed.extend_from_slice(&one);
        mixed.extend_from_slice(&one24);
    }
    assert_eq!(s337m_probe(&mixed), 0);

    // Invalid data type: no marker counted.
    let bad = burst16(0x001D, (3648 * 16) as u16, &payload);
    let four_bad: Vec<u8> = bad.iter().copied().cycle().take(bad.len() * 4).collect();
    assert_eq!(s337m_probe(&four_bad), 0);

    // Marker at the very end: the header bytes read past the buffer are
    // the C zero padding.
    assert_eq!(s337m_probe(&[0x72, 0xF8, 0x1F, 0x4E]), 0);
}

#[test]
fn bswap_helpers_match_c() {
    let mut words = [0x0102u16, 0xAABB, 0x00FF, 0xFF00];
    ff_spdif_bswap_buf16(&mut words, 4);
    assert_eq!(words, [0x0201, 0xBBAA, 0xFF00, 0x00FF]);
    // w smaller than the slice only swaps the first w words.
    let mut words = [0x0102u16, 0xAABB, 0x00FF];
    ff_spdif_bswap_buf16(&mut words, 2);
    assert_eq!(words, [0x0201, 0xBBAA, 0x00FF]);
    // w == 0.
    let mut words = [0x0102u16];
    ff_spdif_bswap_buf16(&mut words, 0);
    assert_eq!(words, [0x0102]);

    // bswap_buf24 reverses 3-byte groups; a trailing partial group is kept.
    let mut data = [1u8, 2, 3, 4, 5, 6, 7];
    bswap_buf24(&mut data);
    assert_eq!(data, [3, 2, 1, 6, 5, 4, 7]);
}

#[test]
fn read_packet_16bit_matches_c() {
    let payload: Vec<u8> = (0..OFFSET_16).map(|i| (i % 251) as u8).collect();
    let file = burst16(0x001C, (3648 * 16) as u16, &payload);

    let mut ctx = AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&file);
    let mut pkt = AVPacket::default();
    assert_eq!(s337m_read_packet(&mut ctx, &mut io, &mut pkt), 0);

    assert_eq!(pkt.size(), OFFSET_16);
    // ff_spdif_bswap_buf16: each 16-bit word is byte-swapped.
    let mut expected = payload.clone();
    for c in expected.chunks_exact_mut(2) {
        c.swap(0, 1);
    }
    assert_eq!(pkt.data(), &expected[..]);

    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_type, media_type::AUDIO);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DOLBY_E);

    // The next read hits EOF.
    assert_eq!(
        s337m_read_packet(&mut ctx, &mut io, &mut pkt),
        AVERROR_EOF
    );
}

#[test]
fn read_packet_24bit_matches_c() {
    let payload: Vec<u8> = (0..OFFSET_20_24).map(|i| (i % 249) as u8).collect();
    let file = burst24(0x1C00, 3648 * 24, &payload);

    let mut ctx = AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&file);
    let mut pkt = AVPacket::default();
    assert_eq!(s337m_read_packet(&mut ctx, &mut io, &mut pkt), 0);

    assert_eq!(pkt.size(), OFFSET_20_24);
    let mut expected = payload.clone();
    bswap_buf24(&mut expected);
    assert_eq!(pkt.data(), &expected[..]);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DOLBY_E);
}

#[test]
fn read_packet_errors_match_c() {
    // Empty input: EOF, no stream created.
    let mut ctx = AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&[]);
    let mut pkt = AVPacket::default();
    assert_eq!(
        s337m_read_packet(&mut ctx, &mut io, &mut pkt),
        AVERROR_EOF
    );
    assert!(ctx.streams.is_empty());

    // Valid marker but an unsupported data type: PATCHWELCOME.
    let file = burst16(0x001D, (3648 * 16) as u16, &[0u8; OFFSET_16]);
    let mut io = MemoryIo::from_slice(&file);
    assert_eq!(
        s337m_read_packet(&mut ctx, &mut io, &mut pkt),
        AVERROR_PATCHWELCOME
    );
    assert!(ctx.streams.is_empty());

    // Truncated payload: AVERROR_EOF.
    let mut short = burst16(0x001C, (3648 * 16) as u16, &[0u8; 10]);
    short.truncate(8 + 10);
    let mut io = MemoryIo::from_slice(&short);
    assert_eq!(
        s337m_read_packet(&mut ctx, &mut io, &mut pkt),
        AVERROR_EOF
    );
    assert!(ctx.streams.is_empty());
}

#[test]
fn s337m_demuxer_trait_matches_c() {
    let mut demuxer = S337mDemuxer;
    assert_eq!(demuxer.name(), "s337m");
    assert_eq!(demuxer.long_name(), "SMPTE 337M");

    let payload = vec![0u8; OFFSET_16];
    let one = burst16(0x001C, (3648 * 16) as u16, &payload);
    let four: Vec<u8> = one.iter().copied().cycle().take(one.len() * 4).collect();
    assert_eq!(demuxer.probe(&four), 51);

    let mut ctx = AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&four);
    demuxer.read_header(&mut ctx, &mut io).unwrap();
    let pkt = demuxer.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.size(), OFFSET_16);
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DOLBY_E);
}

#[test]
fn s337m_cli_ffprobe_matches_c() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        return;
    };
    let payload = vec![0u8; OFFSET_16];
    let one = burst16(0x001C, (3648 * 16) as u16, &payload);
    let four: Vec<u8> = one.iter().copied().cycle().take(one.len() * 4).collect();

    let path = temp_dir("s337m").join("s337m_test.bin");
    std::fs::write(&path, &four).unwrap();

    // Rust probe and packet read on the same bytes.
    assert_eq!(s337m_probe(&four), 51);
    let mut ctx = AVFormatContext::new("t");
    let mut io = MemoryIo::from_slice(&four);
    let mut pkt = AVPacket::default();
    assert_eq!(s337m_read_packet(&mut ctx, &mut io, &mut pkt), 0);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DOLBY_E);

    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "quiet",
            "-show_entries",
            "format=format_name,probe_score:stream=codec_name",
        ])
        .arg(&path)
        .output()
        .expect("run ffprobe");
    let text = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    assert!(text.contains("format_name=s337m"), "{text}");
    assert!(text.contains("probe_score=51"), "{text}");
    assert!(text.contains("codec_name=dolby_e"), "{text}");
}
