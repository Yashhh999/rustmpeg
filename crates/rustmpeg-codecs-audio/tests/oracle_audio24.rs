use rustmpeg_codecs_audio::ac3_channel_layout_tab::{
    AV_CH_LAYOUT_2_1, AV_CH_LAYOUT_2_2, AV_CH_LAYOUT_4POINT0, AV_CH_LAYOUT_5POINT0,
    AV_CH_LAYOUT_MONO, AV_CH_LAYOUT_STEREO, AV_CH_LAYOUT_SURROUND, FF_AC3_CHANNEL_LAYOUT_TAB,
};
use rustmpeg_codecs_audio::dca_exss::{
    ff_dca_exss_parse, DcaExssParser, DCA_EXSS_LBR, DCA_EXSS_XLL,
};
use rustmpeg_codecs_audio::mpegaudiodata::{
    ALLOC_TABLE_1, ALLOC_TABLE_3, ALLOC_TABLE_4, FF_MPA_ALLOC_TABLES, FF_MPA_QUANT_BITS,
    FF_MPA_QUANT_STEPS, FF_MPA_SBLIMIT_TABLE,
};

fn bit_writer() -> BitWriter {
    BitWriter::new()
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u32,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }
    fn put(&mut self, value: u32, n: u32) {
        assert!(n > 0 && n <= 32);
        // MSB-first
        let mut remaining = n;
        while remaining > 0 {
            let take = remaining.min(8 - self.bits);
            let shift = remaining - take;
            let chunk = ((value >> shift) & ((1u32 << take) - 1)) as u32;
            self.acc = (self.acc << take) | chunk;
            self.bits += take;
            remaining -= take;
            if self.bits == 8 {
                self.buf.push(self.acc as u8);
                self.acc = 0;
                self.bits = 0;
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.acc <<= 8 - self.bits;
            self.buf.push(self.acc as u8);
            self.acc = 0;
            self.bits = 0;
        }
        self.buf
    }
}

#[test]
fn ac3_channel_layout_tab_matches_upstream() {
    // Values from libavcodec/ac3_channel_layout_tab.h (release/9.1)
    assert_eq!(AV_CH_LAYOUT_MONO, 0x0004);
    assert_eq!(AV_CH_LAYOUT_STEREO, 0x0003);
    assert_eq!(AV_CH_LAYOUT_SURROUND, 0x0007);
    assert_eq!(AV_CH_LAYOUT_2_1, 0x000B);
    assert_eq!(AV_CH_LAYOUT_4POINT0, 0x0107);
    assert_eq!(AV_CH_LAYOUT_2_2, 0x0603);
    assert_eq!(AV_CH_LAYOUT_5POINT0, 0x0607);
    assert_eq!(
        FF_AC3_CHANNEL_LAYOUT_TAB,
        [
            AV_CH_LAYOUT_STEREO,
            AV_CH_LAYOUT_MONO,
            AV_CH_LAYOUT_STEREO,
            AV_CH_LAYOUT_SURROUND,
            AV_CH_LAYOUT_2_1,
            AV_CH_LAYOUT_4POINT0,
            AV_CH_LAYOUT_2_2,
            AV_CH_LAYOUT_5POINT0,
        ]
    );
}

#[test]
fn mpegaudiodata_tables_match_upstream() {
    assert_eq!(FF_MPA_SBLIMIT_TABLE, [27, 30, 8, 12, 30]);
    assert_eq!(
        FF_MPA_QUANT_STEPS,
        [3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535]
    );
    assert_eq!(
        FF_MPA_QUANT_BITS,
        [-5, -7, 3, -10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );

    // alloc_table_1: 30 rows as in C source
    assert_eq!(ALLOC_TABLE_1.len(), 300);
    // spot checks from C
    assert_eq!(&ALLOC_TABLE_1[0..16], &[4, 0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(&ALLOC_TABLE_1[48..64], &[4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16]);
    assert_eq!(&ALLOC_TABLE_1[176..184], &[3, 0, 1, 2, 3, 4, 5, 16]);
    assert_eq!(&ALLOC_TABLE_1[296..300], &[2, 0, 1, 16]);

    assert_eq!(ALLOC_TABLE_3.len(), 112);
    assert_eq!(&ALLOC_TABLE_3[0..16], &[4, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(&ALLOC_TABLE_3[32..40], &[3, 0, 1, 3, 4, 5, 6, 7]);

    assert_eq!(ALLOC_TABLE_4.len(), 196);
    assert_eq!(&ALLOC_TABLE_4[0..16], &[4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    assert_eq!(&ALLOC_TABLE_4[64..72], &[3, 0, 1, 3, 4, 5, 6, 7]);
    assert_eq!(&ALLOC_TABLE_4[120..124], &[2, 0, 1, 3]);
    assert_eq!(&ALLOC_TABLE_4[192..196], &[2, 0, 1, 3]);

    assert_eq!(FF_MPA_ALLOC_TABLES.len(), 5);
    assert!(std::ptr::eq(FF_MPA_ALLOC_TABLES[0].as_ptr(), ALLOC_TABLE_1.as_ptr()));
    assert!(std::ptr::eq(FF_MPA_ALLOC_TABLES[1].as_ptr(), ALLOC_TABLE_1.as_ptr()));
    assert!(std::ptr::eq(FF_MPA_ALLOC_TABLES[2].as_ptr(), ALLOC_TABLE_3.as_ptr()));
    assert!(std::ptr::eq(FF_MPA_ALLOC_TABLES[3].as_ptr(), ALLOC_TABLE_3.as_ptr()));
    assert!(std::ptr::eq(FF_MPA_ALLOC_TABLES[4].as_ptr(), ALLOC_TABLE_4.as_ptr()));
}

#[test]
fn dca_exss_parse_minimal_core_asset() {
    // Build a minimal EXSS header with:
    // sync(32)=0x64582025, user(8)=0, exss_index(2)=0, wide_hdr(1)=0,
    // header_size(8)=N-1, exss_size(16)=M-1, static_fields_present(1)=0
    // then 1 asset: asset_size(16)=asset_size-1, asset descriptor...
    // We'll craft a small valid stream: coding mode 1 (XLL lossless, no CBR).
    let mut w = bit_writer();
    w.put(0x64582025, 32); // sync
    w.put(0, 8); // user defined
    w.put(0, 2); // exss_index
    w.put(0, 1); // wide_hdr (short)
    // header_size in bytes, stored as (value-1) in 8 bits; we'll patch later.
    let header_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 8); // placeholder header_size-1
    // exss_size_nbits = 16. exss_size stored as (value-1)
    // We'll compute exss_size as total bytes of our buffer (approx). Patch later.
    let exss_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 16); // placeholder exss_size-1
    // static_fields_present = 0
    w.put(0, 1);
    // npresents=1, nassets=1 implied. asset_size (16 bits) = (asset_size-1)
    let asset_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 16); // placeholder asset_size-1

    // asset descriptor: descr_size(9)=N-1, asset_index(3)=0
    // static_fields_present was 0 => skip static metadata block
    // drc_present(1)=0, dn_present(1)=0, (mixing meta skipped because static_fields_present==0)
    // coding_mode(2)=1 (lossless, XLL only) => parse_xll_parameters
    // xll_size(exss_size_nbits=16)=1-1=0, xll_sync_present(1)=0
    // extension_mask has XLL => hd_stream_id(3)=5
    let descr_start_bit = w.buf.len() * 8 + w.bits as usize;
    let descr_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 9); // placeholder descr_size-1
    w.put(0, 3); // asset_index
    // static_fields_present==0 so no static metadata
    // DRC present
    w.put(0, 1); // drc_present
    // dialog norm present
    w.put(0, 1); // dn_present
    // mix_metadata_enabled is 0
    // coding_mode
    w.put(1, 2); // coding_mode = 1 => XLL only
    // parse_xll_parameters: xll_size (16 bits) = 0 => 1 byte
    w.put(0, 16); // xll_size-1
    w.put(0, 1); // xll_sync_present
    // extension_mask has XLL => hd_stream_id
    w.put(5, 3); // hd_stream_id
    // pad to byte align within descriptor? seek will enforce descr end.
    let descr_end_bit = w.buf.len() * 8 + w.bits as usize;
    let descr_size_bytes = ((descr_end_bit - descr_start_bit) + 7) / 8;
    // pad descriptor to full bytes
    let pad_bits = descr_size_bytes * 8 - (descr_end_bit - descr_start_bit);
    if pad_bits > 0 {
        w.put(0, pad_bits as u32);
    }

    // Now we need to patch header_size, exss_size, asset_size, descr_size.
    let mut buf = w.finish();
    // header is everything we wrote; one asset of 1 byte follows.
    let header_size = buf.len();
    let asset_size = 1usize;
    let exss_size = header_size + asset_size;
    buf.push(0u8); // asset data byte
    let exss_size_m1 = ((exss_size - 1) as u32) & 0xffff;
    let asset_size_m1 = ((asset_size - 1) as u32) & 0xffff;
    let descr_size_m1 = ((descr_size_bytes - 1) as u32) & 0x1ff;
    let header_size_m1 = ((header_size - 1) as u32) & 0xff;
    set_bits(&mut buf, header_size_pos, 8, header_size_m1);
    set_bits(&mut buf, exss_size_pos, 16, exss_size_m1);
    set_bits(&mut buf, asset_size_pos, 16, asset_size_m1);
    set_bits(&mut buf, descr_size_pos, 9, descr_size_m1);

    let mut parser = DcaExssParser::default();
    let ret = ff_dca_exss_parse(&mut parser, &buf, buf.len());
    assert_eq!(ret, 0, "parse failed: {ret}");
    assert_eq!(parser.exss_index, 0);
    assert_eq!(parser.static_fields_present, 0);
    assert_eq!(parser.npresents, 1);
    assert_eq!(parser.nassets, 1);
    let a = &parser.assets[0];
    assert_eq!(a.coding_mode, 1);
    assert_eq!(a.extension_mask & DCA_EXSS_XLL, DCA_EXSS_XLL);
    assert_eq!(a.xll_size, 1);
    assert_eq!(a.xll_sync_present, 0);
    assert_eq!(a.hd_stream_id, 5);
}

#[test]
fn dca_exss_parse_lbr_asset() {
    // coding mode 2 (LBR), static_fields_present=0
    let mut w = bit_writer();
    w.put(0x64582025, 32);
    w.put(0, 8);
    w.put(0, 2); // exss_index
    w.put(0, 1); // wide_hdr
    let header_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 8);
    let exss_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 16);
    w.put(0, 1); // static_fields_present
    let asset_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 16);
    let descr_start_bit = w.buf.len() * 8 + w.bits as usize;
    let descr_size_pos = w.buf.len() * 8 + w.bits as usize;
    w.put(0, 9);
    w.put(2, 3); // asset_index
    w.put(0, 1); // drc_present
    w.put(0, 1); // dn_present
    w.put(2, 2); // coding_mode = 2 (LBR)
    // parse_lbr_parameters: lbr_size(14)=9 => 10 bytes, lbr_sync_present(1)=0
    w.put(9, 14);
    w.put(0, 1);
    let descr_end_bit = w.buf.len() * 8 + w.bits as usize;
    let descr_size_bytes = ((descr_end_bit - descr_start_bit) + 7) / 8;
    let pad_bits = descr_size_bytes * 8 - (descr_end_bit - descr_start_bit);
    if pad_bits > 0 {
        w.put(0, pad_bits as u32);
    }
    let mut buf = w.finish();
    let header_size = buf.len();
    let asset_size = 10usize; // must fit lbr_size
    let exss_size = header_size + asset_size;
    buf.extend(std::iter::repeat(0u8).take(asset_size));
    let header_size_m1 = ((header_size - 1) as u32) & 0xff;
    let exss_size_m1 = ((exss_size - 1) as u32) & 0xffff;
    let asset_size_m1 = ((asset_size - 1) as u32) & 0xffff;
    let descr_size_m1 = ((descr_size_bytes - 1) as u32) & 0x1ff;
    set_bits(&mut buf, header_size_pos, 8, header_size_m1);
    set_bits(&mut buf, exss_size_pos, 16, exss_size_m1);
    set_bits(&mut buf, asset_size_pos, 16, asset_size_m1);
    set_bits(&mut buf, descr_size_pos, 9, descr_size_m1);

    let mut parser = DcaExssParser::default();
    let ret = ff_dca_exss_parse(&mut parser, &buf, buf.len());
    assert_eq!(ret, 0, "parse failed: {ret}");
    let a = &parser.assets[0];
    assert_eq!(a.asset_index, 2);
    assert_eq!(a.coding_mode, 2);
    assert_eq!(a.extension_mask & DCA_EXSS_LBR, DCA_EXSS_LBR);
    assert_eq!(a.lbr_size, 10);
    assert_eq!(a.lbr_offset, header_size as i32);
}

fn set_bits(buf: &mut [u8], bit_pos: usize, n: usize, value: u32) {
    for i in 0..n {
        let src_bit = (n - 1 - i) as u32;
        let bit = ((value >> src_bit) & 1) as u8;
        let dst = bit_pos + i;
        let byte = dst / 8;
        let shift = 7 - (dst % 8);
        if bit == 1 {
            buf[byte] |= 1 << shift;
        } else {
            buf[byte] &= !(1 << shift);
        }
    }
}

fn find_tool(name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(format!("{name}.exe"));
        if cand.is_file() {
            // skip rustmpeg shadow
            let out = std::process::Command::new(&cand).arg("-version").output();
            if let Ok(out) = out {
                let s = String::from_utf8_lossy(&out.stdout).to_string()
                    + &String::from_utf8_lossy(&out.stderr);
                if s.to_lowercase().contains("rustmpeg") {
                    continue;
                }
            }
            return Some(cand);
        }
        let cand = dir.join(name);
        if cand.is_file() {
            let out = std::process::Command::new(&cand).arg("-version").output();
            if let Ok(out) = out {
                let s = String::from_utf8_lossy(&out.stdout).to_string()
                    + &String::from_utf8_lossy(&out.stderr);
                if s.to_lowercase().contains("rustmpeg") {
                    continue;
                }
            }
            return Some(cand);
        }
    }
    None
}

#[test]
fn oracle_ac3_channel_layout_vs_ffmpeg() {
    let ffmpeg = match find_tool("ffmpeg") {
        Some(p) => p,
        None => {
            eprintln!("SKIP: ffmpeg not found");
            return;
        }
    };
    let ffprobe = match find_tool("ffprobe") {
        Some(p) => p,
        None => {
            eprintln!("SKIP: ffprobe not found");
            return;
        }
    };
    let tmp = std::env::temp_dir().join("rustmpeg_oracle_audio24");
    let _ = std::fs::create_dir_all(&tmp);

    // (channels, ffmpeg_layout_name, acmod)
    let cases = [
        ("mono", "mono", 1usize),
        ("stereo", "stereo", 2usize),
    ];
    for (layout, expected_name, acmod) in cases {
        let out = tmp.join(format!("ac3_{layout}.ac3"));
        let status = std::process::Command::new(&ffmpeg)
            .args([
                "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=0.1:sample_rate=48000",
                "-ac", if layout == "mono" { "1" } else { "2" },
                "-c:a", "ac3", "-b:a", "128k",
            ])
            .arg(&out)
            .status()
            .expect("ffmpeg run");
        assert!(status.success(), "ffmpeg failed for {layout}");

        let probe = std::process::Command::new(&ffprobe)
            .args([
                "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=channel_layout,channels",
                "-of", "default=nw=1:nk=1",
            ])
            .arg(&out)
            .output()
            .expect("ffprobe");
        let s = String::from_utf8_lossy(&probe.stdout).to_string();
        assert!(s.contains(expected_name), "ffprobe missing {expected_name} for {layout}: {s}");

        // Our table maps acmod -> mask; confirm the mask matches the expected layout constant.
        let mask = FF_AC3_CHANNEL_LAYOUT_TAB[acmod];
        let expected_mask = match expected_name {
            "mono" => AV_CH_LAYOUT_MONO,
            "stereo" => AV_CH_LAYOUT_STEREO,
            _ => unreachable!(),
        };
        assert_eq!(mask, expected_mask, "acmod {acmod} mask mismatch");
        let _ = std::fs::remove_file(&out);
    }
    let _ = std::fs::remove_dir(&tmp);
}
