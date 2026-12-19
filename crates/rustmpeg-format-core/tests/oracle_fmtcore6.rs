//! Oracle tests for the sixth wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `rmsipr.c`, `qtpalette.c` and `dvbtxt.c`.
//!
//! Expected values come from the unmodified release/9.1 C sources: the SIPR
//! reorder and palette expectations were produced by compiling the upstream
//! `.c` files with gcc against minimal harness stubs in
//! `%TEMP%/opencode/w209_fmtcore`, and the teletext probe is checked against
//! the installed FFmpeg 9.1 `ffprobe` on a crafted raw buffer.

use std::process::Command;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CINEPAK;
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::dvbtxt::{
    DvbtxtDemuxer, data_identifier_is_teletext, data_unit_id_is_teletext, dvbtxt_probe,
};
use rustmpeg_format_core::qtpalette::ff_get_qtpalette;
use rustmpeg_format_core::rmsipr::{FF_SIPR_SUBPK_SIZE, ff_rm_reorder_sipr_data};
use rustmpeg_util::error::AVERROR_EOF;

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
    let dir =
        std::env::temp_dir().join(format!("rustmpeg_fmtcore6_{}_{}", name, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Decode a whitespace-separated hex dump (the C oracle output format).
fn hex_bytes(s: &str) -> Vec<u8> {
    s.split_whitespace()
        .map(|t| u8::from_str_radix(t, 16).unwrap())
        .collect()
}

fn palette_ctx(data: &[u8]) -> AVIOContext<()> {
    let len = data.len() as i32;
    AVIOContext::ffio_init_read_context(data.to_vec(), len)
}

// ===========================================================================
// rmsipr.c
// ===========================================================================

#[test]
fn sipr_reorder_golden_matches_c() {
    // ff_sipr_subpk_size printed by the C harness.
    assert_eq!(FF_SIPR_SUBPK_SIZE, [29, 19, 37, 20]);

    // 96-byte buffer, buf[i] = i * 37 + 11, ff_rm_reorder_sipr_data(buf, 96, 1)
    // (bs == 2) -- the exact gcc-compiled rmsipr.c output.
    let golden = hex_bytes(
        "26 39 67 0d 9f c0 e9 86 79 6d 3f a2 df ae 98 b4 04 48 a5 c3 f5 4e 30 5e b1 a1 d9 f2 e2 45 61 0e 29 57 ef bd 7d 64 54 ec 23 f8 9e 70 55 92 83 d6 76 7c 3c e8 8f 36 cd c6 d3 80 58 8c b7 07 01 0b 4b 42 95 0a c7 5b ab 14 73 11 1a 17 dc 9b 51 fb 2c c4 e5 ba 2f 89 33 1d ca 6a 7a 32 d0 20 a8 fe",
    );
    assert_eq!(golden.len(), 96);

    let mut buf = [0u8; 96];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i * 37 + 11) as u8;
    }
    ff_rm_reorder_sipr_data(&mut buf, 96, 1);
    assert_eq!(buf.as_slice(), golden.as_slice());

    // bs == 0 is a no-op, exactly like the C loops that never run.
    let mut noop = [0xABu8; 8];
    ff_rm_reorder_sipr_data(&mut noop, 1, 1);
    assert_eq!(noop, [0xABu8; 8]);
}

// ===========================================================================
// qtpalette.c
// ===========================================================================

#[test]
fn qtpalette_golden_matches_c() {
    // Sample description prefix: 82 fixed bytes, depth/greyscale, table id.
    fn desc(bit_depth: u8, greyscale: bool, color_table_id: u16) -> Vec<u8> {
        let mut d = vec![0u8; 82];
        let tmp = u16::from(bit_depth) | if greyscale { 0x20 } else { 0 };
        d.extend_from_slice(&tmp.to_be_bytes());
        d.extend_from_slice(&color_table_id.to_be_bytes());
        d
    }

    // 8-bit greyscale: gcc qtpalette.c harness prints the first/last 8 as
    // ffffffff fffefefe ... ff010101 ff000000, position after reads 86.
    let mut pal = [0xEEEE_EEEEu32; 256];
    let mut pb = palette_ctx(&desc(8, true, 1));
    assert_eq!(ff_get_qtpalette(0, &mut pb, &mut pal), 1);
    assert_eq!(
        &pal[..8],
        &[
            0xFFFF_FFFF,
            0xFFFE_FEFE,
            0xFFFD_FDFD,
            0xFFFC_FCFC,
            0xFFFB_FBFB,
            0xFFFA_FAFA,
            0xFFF9_F9F9,
            0xFFF8_F8F8,
        ]
    );
    assert_eq!(
        &pal[248..],
        &[
            0xFF07_0707,
            0xFF06_0606,
            0xFF05_0505,
            0xFF04_0404,
            0xFF03_0303,
            0xFF02_0202,
            0xFF01_0101,
            0xFF00_0000,
        ]
    );
    assert_eq!(pb.avio_tell(), 86);

    // 4-bit greyscale: color_dec = 256/15 = 17.
    let mut pal = [0xEEEE_EEEEu32; 256];
    let mut pb = palette_ctx(&desc(4, true, 1));
    assert_eq!(ff_get_qtpalette(0, &mut pb, &mut pal), 1);
    let grey4: [u32; 16] = [
        0xFFFF_FFFF,
        0xFFEE_EEEE,
        0xFFDD_DDDD,
        0xFFCC_CCCC,
        0xFFBB_BBBB,
        0xFFAA_AAAA,
        0xFF99_9999,
        0xFF88_8888,
        0xFF77_7777,
        0xFF66_6666,
        0xFF55_5555,
        0xFF44_4444,
        0xFF33_3333,
        0xFF22_2222,
        0xFF11_1111,
        0xFF00_0000,
    ];
    assert_eq!(&pal[..16], &grey4);

    // 8-bit default Macintosh palette.
    let mut pal = [0xEEEE_EEEEu32; 256];
    let mut pb = palette_ctx(&desc(8, false, 1));
    assert_eq!(ff_get_qtpalette(0, &mut pb, &mut pal), 1);
    assert_eq!(
        &pal[..8],
        &[
            0xFFFF_FFFF,
            0xFFFF_FFCC,
            0xFFFF_FF99,
            0xFFFF_FF66,
            0xFFFF_FF33,
            0xFFFF_FF00,
            0xFFFF_CCFF,
            0xFFFF_CCCC,
        ]
    );
    assert_eq!(pal[255], 0xFF00_0000);

    // Explicit color table (start 1, end 3): each color is four BE 16-bit
    // integers and only the TOP 8 bits of R/G/B are used.
    let mut d = desc(4, false, 0);
    d.extend_from_slice(&1u32.to_be_bytes()); // color_start
    d.extend_from_slice(&0u16.to_be_bytes()); // flags
    d.extend_from_slice(&3u16.to_be_bytes()); // color_end
    for i in 1..=3u8 {
        d.extend_from_slice(&[0, 0]);
        d.extend_from_slice(&[0x10 * i, 0]);
        d.extend_from_slice(&[0x20 * i, 0]);
        d.extend_from_slice(&[0x30 * i, 0]);
    }
    let mut pal = [0xEEEE_EEEEu32; 256];
    let mut pb = palette_ctx(&d);
    assert_eq!(ff_get_qtpalette(0, &mut pb, &mut pal), 1);
    assert_eq!(
        &pal[..5],
        &[
            0xEEEE_EEEE,
            0xFF10_2030,
            0xFF20_4060,
            0xFF30_6090,
            0xEEEE_EEEE
        ]
    );

    // Cinepak + greyscale is rejected before the depth test; palette untouched.
    let mut pal = [0xEEEE_EEEEu32; 256];
    assert_eq!(
        ff_get_qtpalette(
            AV_CODEC_ID_CINEPAK,
            &mut palette_ctx(&desc(8, true, 1)),
            &mut pal
        ),
        0
    );
    assert!(pal.iter().all(|&v| v == 0xEEEE_EEEE));

    // Non-palettized depth.
    assert_eq!(
        ff_get_qtpalette(0, &mut palette_ctx(&desc(3, false, 1)), &mut pal),
        0
    );

    // color_start > 255: the table loop is skipped but the depth is valid.
    let mut d = desc(8, false, 0);
    d.extend_from_slice(&256u32.to_be_bytes());
    d.extend_from_slice(&0u16.to_be_bytes());
    d.extend_from_slice(&300u16.to_be_bytes());
    let mut pal = [0xEEEE_EEEEu32; 256];
    assert_eq!(ff_get_qtpalette(0, &mut palette_ctx(&d), &mut pal), 1);
    assert!(pal.iter().all(|&v| v == 0xEEEE_EEEE));
}

// ===========================================================================
// dvbtxt.c
// ===========================================================================

#[test]
fn dvbtxt_helpers_and_probe_match_c() {
    for v in 0..=255i32 {
        assert_eq!(
            data_identifier_is_teletext(v),
            (0x10..=0x1F).contains(&v) || (0x99..=0x9B).contains(&v)
        );
        assert_eq!(data_unit_id_is_teletext(v), v == 2 || v == 3);
    }

    // identifier 0x10 + three 46-byte units [0x02, 0x2c, 44 zero bytes].
    let mut good = vec![0x10u8];
    for _ in 0..3 {
        good.push(0x02);
        good.push(0x2c);
        good.extend_from_slice(&[0u8; 44]);
    }
    assert_eq!(good.len(), 139);
    assert_eq!(dvbtxt_probe(&good), 50);

    // (buf_size + 45) % 184 must be 0: 138 and 140 are rejected.
    assert_eq!(dvbtxt_probe(&good[..138]), 0);
    let mut longer = good.clone();
    longer.push(0);
    assert_eq!(dvbtxt_probe(&longer), 0);

    // Stuffing unit id 0xff is accepted, a bad length is not.
    let mut stuffing = good.clone();
    stuffing[1] = 0xff;
    assert_eq!(dvbtxt_probe(&stuffing), 50);
    let mut bad_len = good.clone();
    bad_len[2] = 0x2d;
    assert_eq!(dvbtxt_probe(&bad_len), 0);
}

#[test]
fn dvbtxt_demuxer_raw_packets() {
    let mut demux = DvbtxtDemuxer::new();
    assert_eq!(demux.name(), "dvbtxt");
    assert_eq!(demux.long_name(), "dvbtxt");
    assert_eq!(demux.probe(&[0u8; 139]), 0);

    let data: Vec<u8> = (0..1500u32).map(|i| (i % 253) as u8).collect();
    let mut ctx = AVFormatContext::new("t");
    let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_type, 3); // AVMEDIA_TYPE_SUBTITLE
    assert_eq!(ctx.streams[0].codecpar.codec_id, 512); // AV_CODEC_ID_DVB_TELETEXT
    assert_eq!(ctx.streams[0].start_time, 0);

    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.data(), &data[..1024]);
    assert_eq!(pkt.pos, 0);
    assert_eq!(pkt.stream_index, 0);
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.data(), &data[1024..]);
    assert_eq!(pkt.pos, 1024);
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}

#[test]
fn dvbtxt_cli_ffprobe_matches_c() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        return;
    };
    let mut file = vec![0x10u8];
    for _ in 0..3 {
        file.push(0x02);
        file.push(0x2c);
        file.extend_from_slice(&[0u8; 44]);
    }
    let path = temp_dir("dvbtxt").join("teletext.bin");
    std::fs::write(&path, &file).unwrap();

    // Rust probe on the same bytes.
    assert_eq!(dvbtxt_probe(&file), 50);

    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "quiet",
            "-show_entries",
            "format=format_name,probe_score:stream=codec_name,codec_type",
            "-of",
            "default=nw=1",
        ])
        .arg(&path)
        .output()
        .expect("run ffprobe");
    let text = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    assert!(text.contains("format_name=dvbtxt"), "{text}");
    assert!(text.contains("probe_score=50"), "{text}");
    assert!(text.contains("codec_name=dvb_teletext"), "{text}");
    assert!(text.contains("codec_type=subtitle"), "{text}");
}
