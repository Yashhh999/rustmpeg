//! Differential oracle tests against system FFmpeg 9.1 (Gyan full build)
//! for the raw DVB subtitle demuxer (`dvbsub`) and the binary-text family
//! (`bin`/`xbin`/`adf`/`idf`, all in `libavformat/bintext.c`).
//!
//! Fixture bytes are embedded as hex under `tests/dvbsub` and `tests/bintext`.
//! Expected values were read from:
//!
//! ```text
//! ffprobe -v error -show_streams -show_packets -show_format \
//!         -show_data_hash CRC32 [-show_data] in.bin
//! ```
//!
//! (`dvbsub` fixtures are forced with `-f dvbsub`; the `.bin` fixtures rely on
//! the extension fallback exactly like upstream, which is why the oracle probe
//! is taken through [`bin_probe`] with the filename. `adf` has no probe at
//! all upstream: ffprobe's `probe_score=50` is the extension fallback, so the
//! trait probe - which has no filename - is asserted as 0.)
//!
//! The packet payload hash is ffprobe's `data_hash=CRC32:` value, recomputed
//! with `ff_crcEDB88320_update(0xFFFFFFFF, ..) ^ 0xFFFFFFFF` (the AV_CRC_32_IEEE
//! convention). Demuxer-level packet fields (`pts`, `dts`, `duration`) are
//! checked against what the C demuxer sets: `av_get_packet` leaves them
//! unset; ffprobe's displayed `pts=0 dts=0 duration=1` are filled in later by
//! the generic `ff_read_packet` path.
//!
//! `probe_score` for the `.xbin`/`.idf` fixtures is 100 in ffprobe and for
//! `basic.bin`/`efi2.bin`/`sauce.bin` it is 50/51/51; `format_name` is quoted
//! per fixture.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_BINTEXT, AV_CODEC_ID_DVB_SUBTITLE, AV_CODEC_ID_IDF, AV_CODEC_ID_XBIN,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::aviobuf::ff_crcEDB88320_update;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::format::media_type;
use rustmpeg_formats_subs::bintext::{
    AdfDemuxer, BintextDemuxer, IdfDemuxer, XbinDemuxer, bin_probe, idf_probe, xbin_probe,
};
use rustmpeg_formats_subs::dvbsub::{DvbsubDemuxer, dvbsub_probe};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag,
};

/// ffprobe's `data_hash=CRC32` (AV_CRC_32_IEEE, init/final xor).
fn crc32(data: &[u8]) -> u32 {
    ff_crcEDB88320_update(u32::MAX, data) ^ u32::MAX
}

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

// ---------------------------------------------------------------------------
// dvbsub
// ---------------------------------------------------------------------------

struct DvbFixture {
    name: &'static str,
    hex: &'static str,
    probe: i32,
    /// (size, pos) of each ffprobe packet.
    packets: &'static [(usize, i64)],
}

const DVB: &[DvbFixture] = &[
    // 12 valid data units followed by filler: probe 50, one 1024-byte packet.
    DvbFixture {
        name: "sample.dvb",
        hex: "tests/dvbsub/sample.dvb.hex",
        probe: 50,
        packets: &[(1024, 0)],
    },
    // 2500 bytes: 1024 + 1024 + 452.
    DvbFixture {
        name: "multi.dvb",
        hex: "tests/dvbsub/multi.dvb.hex",
        probe: 50,
        packets: &[(1024, 0), (1024, 1024), (452, 2048)],
    },
    // No valid unit: probe 0, but the raw demuxer still emits the bytes.
    DvbFixture {
        name: "zero.dvb",
        hex: "tests/dvbsub/zero.dvb.hex",
        probe: 0,
        packets: &[(100, 0)],
    },
];

fn check_dvb(f: &DvbFixture) {
    let data = load_hex(f.hex);
    assert_eq!(dvbsub_probe(&data), f.probe, "{} probe", f.name);

    let mut demux = DvbsubDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    assert_eq!(ctx.streams.len(), 1, "{} stream count", f.name);
    let st = &ctx.streams[0];
    assert_eq!(
        st.codecpar.codec_id, AV_CODEC_ID_DVB_SUBTITLE,
        "{} codec",
        f.name
    );
    assert_eq!(
        st.codecpar.codec_type,
        media_type::SUBTITLE,
        "{} type",
        f.name
    );
    assert_eq!(st.start_time, 0, "{} start_time", f.name);
    assert_eq!(
        st.time_base,
        AVRational::new(1, 90000),
        "{} time_base",
        f.name
    );
    assert_eq!(st.pts_wrap_bits, 33, "{} pts_wrap_bits", f.name);
    assert_eq!(ctx.format_name, "dvbsub", "{} format", f.name);

    for (i, &(size, pos)) in f.packets.iter().enumerate() {
        let p: AVPacket = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.size(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(
            p.data(),
            &data[pos as usize..pos as usize + size],
            "{} pkt {i} data",
            f.name
        );
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(p.pts, AV_NOPTS_VALUE, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, AV_NOPTS_VALUE, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, 0, "{} pkt {i} duration", f.name);
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );
}

#[test]
fn oracle_dvbsub() {
    for f in DVB {
        check_dvb(f);
    }
}

// ---------------------------------------------------------------------------
// bintext family
// ---------------------------------------------------------------------------

/// Which fourcc group of `bintext.c` a fixture exercises.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bin,
    Xbin,
    Adf,
    Idf,
}

struct BinFixture {
    name: &'static str,
    hex: &'static str,
    kind: Kind,
    /// Probe with the fixture's filename (the extension matters for bin/adf).
    probe_with_name: i32,
    /// Probe through [`InputFormat::probe`] (no filename available).
    probe_trait: i32,
    width: i32,
    height: i32,
    codec_id: i32,
    extradata_len: usize,
    extradata_crc: u32,
    pkt_pos: i64,
    pkt_size: usize,
    pkt_crc: u32,
    /// ffprobe `TAG:` entries of the format, in order.
    tags: &'static [(&'static str, &'static str)],
}

const BIN: &[BinFixture] = &[
    // 4000 bytes = 80x25 cells of 2 bytes; ffprobe format_name=bin,
    // probe_score=50, packet pts=0 dts=0 duration=1 (generic layer).
    BinFixture {
        name: "basic.bin",
        hex: "tests/bintext/basic.bin.hex",
        kind: Kind::Bin,
        probe_with_name: 50,
        probe_trait: 0,
        width: 640,
        height: 400,
        codec_id: AV_CODEC_ID_BINTEXT,
        extradata_len: 2,
        extradata_crc: 0x0b1b00ae,
        pkt_pos: 0,
        pkt_size: 4000,
        pkt_crc: 0xe0e4_d2de,
        tags: &[],
    },
    // 4000 bytes + EFI2 trailer; probe 51 without the extension.
    BinFixture {
        name: "efi2.bin",
        hex: "tests/bintext/efi2.bin.hex",
        kind: Kind::Bin,
        probe_with_name: 51,
        probe_trait: 51,
        width: 640,
        height: 400,
        codec_id: AV_CODEC_ID_BINTEXT,
        extradata_len: 2,
        extradata_crc: 0x0b1b00ae,
        pkt_pos: 0,
        pkt_size: 4000,
        pkt_crc: 0xe0e4_d2de,
        tags: &[
            ("filename", "THEFILE"),
            ("author", "An Author"),
            ("publisher", "Pub"),
            ("title", "A Title"),
        ],
    },
    // SAUCE trailer sets the width (t1=100 -> 800); height comes from
    // calculate_height: (4000 / ((800>>3)*2)) << 4 = 320.
    BinFixture {
        name: "sauce.bin",
        hex: "tests/bintext/sauce.bin.hex",
        kind: Kind::Bin,
        probe_with_name: 51,
        probe_trait: 1,
        width: 800,
        height: 320,
        codec_id: AV_CODEC_ID_BINTEXT,
        extradata_len: 2,
        extradata_crc: 0x0b1b00ae,
        pkt_pos: 0,
        pkt_size: 4000,
        pkt_crc: 0xe0e4_d2de,
        tags: &[
            ("title", "Sauce Title"),
            ("artist", "Sauce Artist"),
            ("encoder", "SAUCE Enc"),
        ],
    },
    // flags 0x13 = palette|font|512-byte font rows; fontheight 16, so
    // extradata is 2 + 48 + 16*512 = 8242 and the payload starts at 8251.
    BinFixture {
        name: "basic.xbin",
        hex: "tests/bintext/basic.xbin.hex",
        kind: Kind::Xbin,
        probe_with_name: 100,
        probe_trait: 100,
        width: 320,
        height: 400,
        codec_id: AV_CODEC_ID_BINTEXT, // flags & 4 clear
        extradata_len: 8242,
        extradata_crc: 0x6d44_d9b0,
        pkt_pos: 8251,
        pkt_size: 768,
        pkt_crc: 0xb0c0_df2a,
        tags: &[],
    },
    // flags 0x04 = XBIN codec, no palette/font; extradata is 08 04.
    BinFixture {
        name: "nofont.xbin",
        hex: "tests/bintext/nofont.xbin.hex",
        kind: Kind::Xbin,
        probe_with_name: 100,
        probe_trait: 100,
        width: 640,
        height: 240,
        codec_id: AV_CODEC_ID_XBIN,
        extradata_len: 2,
        extradata_crc: 0x8e6d_5cee,
        pkt_pos: 11,
        pkt_size: 768,
        pkt_crc: 0xb0c0_df2a,
        tags: &[],
    },
    BinFixture {
        name: "basic.adf",
        hex: "tests/bintext/basic.adf.hex",
        kind: Kind::Adf,
        probe_with_name: 50, // extension fallback; no read_probe upstream
        probe_trait: 0,
        width: 640,
        height: 96,
        codec_id: AV_CODEC_ID_BINTEXT,
        extradata_len: 4146,
        extradata_crc: 0x2ba9_b397,
        pkt_pos: 4289,
        pkt_size: 1000,
        pkt_crc: 0xdcb0_4117,
        tags: &[],
    },
    BinFixture {
        name: "basic.idf",
        hex: "tests/bintext/basic.idf.hex",
        kind: Kind::Idf,
        probe_with_name: 100,
        probe_trait: 100,
        width: 640,
        height: 192,
        codec_id: AV_CODEC_ID_IDF,
        extradata_len: 4146,
        extradata_crc: 0x11f1_c62b,
        pkt_pos: 12,
        pkt_size: 2000,
        pkt_crc: 0xed67_ca67,
        tags: &[],
    },
];

fn probe_trait(f: &BinFixture, data: &[u8]) -> i32 {
    match f.kind {
        Kind::Bin => BintextDemuxer::new().probe(data),
        Kind::Xbin => XbinDemuxer::new().probe(data),
        Kind::Adf => AdfDemuxer::new().probe(data),
        Kind::Idf => IdfDemuxer::new().probe(data),
    }
}

fn probe_with_name(f: &BinFixture, data: &[u8]) -> i32 {
    match f.kind {
        Kind::Bin => bin_probe(data, Some(f.name)),
        Kind::Xbin => xbin_probe(data),
        Kind::Adf => {
            // No probe upstream; av_probe_input_format3 falls back to the
            // extension list, which the trait cannot see.
            if f.name.ends_with(".adf") { 50 } else { 0 }
        }
        Kind::Idf => idf_probe(data),
    }
}

/// Read the header and the single packet; returns the context and packet.
fn demux_bin(f: &BinFixture) -> (AVFormatContext, AVPacket) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut pkt = None;
    match f.kind {
        Kind::Bin => {
            let mut d = BintextDemuxer::new();
            d.read_header(&mut ctx, &mut io).unwrap();
            pkt = Some(d.read_packet(&mut ctx, &mut io).unwrap());
            assert_eq!(
                d.read_packet(&mut ctx, &mut io).unwrap_err(),
                AVERROR_INVALIDDATA
            );
        }
        Kind::Xbin => {
            let mut d = XbinDemuxer::new();
            d.read_header(&mut ctx, &mut io).unwrap();
            pkt = Some(d.read_packet(&mut ctx, &mut io).unwrap());
            assert_eq!(
                d.read_packet(&mut ctx, &mut io).unwrap_err(),
                AVERROR_INVALIDDATA
            );
        }
        Kind::Adf => {
            let mut d = AdfDemuxer::new();
            d.read_header(&mut ctx, &mut io).unwrap();
            pkt = Some(d.read_packet(&mut ctx, &mut io).unwrap());
            assert_eq!(
                d.read_packet(&mut ctx, &mut io).unwrap_err(),
                AVERROR_INVALIDDATA
            );
        }
        Kind::Idf => {
            let mut d = IdfDemuxer::new();
            d.read_header(&mut ctx, &mut io).unwrap();
            pkt = Some(d.read_packet(&mut ctx, &mut io).unwrap());
            assert_eq!(
                d.read_packet(&mut ctx, &mut io).unwrap_err(),
                AVERROR_INVALIDDATA
            );
        }
    }
    (ctx, pkt.unwrap())
}

fn check_bin(f: &BinFixture) {
    let data = load_hex(f.hex);
    assert_eq!(
        probe_with_name(f, &data),
        f.probe_with_name,
        "{} probe (name)",
        f.name
    );
    assert_eq!(
        probe_trait(f, &data),
        f.probe_trait,
        "{} probe (trait)",
        f.name
    );

    let (ctx, pkt) = demux_bin(f);
    assert_eq!(ctx.streams.len(), 1, "{} stream count", f.name);
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_type, media_type::VIDEO, "{} type", f.name);
    assert_eq!(st.codecpar.width, f.width, "{} width", f.name);
    assert_eq!(st.codecpar.height, f.height, "{} height", f.name);
    assert_eq!(st.time_base, AVRational::new(1, 25), "{} time_base", f.name);
    assert_eq!(st.pts_wrap_bits, 60, "{} pts_wrap_bits", f.name);
    assert_eq!(
        st.codecpar.extradata.len(),
        f.extradata_len,
        "{} extradata len",
        f.name
    );
    assert_eq!(
        crc32(&st.codecpar.extradata),
        f.extradata_crc,
        "{} extradata crc",
        f.name
    );

    let mut tags: Vec<(String, String)> = Vec::new();
    if let Some(md) = &ctx.metadata {
        for e in md.entries() {
            tags.push((e.key.clone(), e.value.clone().unwrap_or_default()));
        }
    }
    let expected: Vec<(String, String)> = f
        .tags
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    assert_eq!(tags, expected, "{} tags", f.name);

    assert_eq!(pkt.size(), f.pkt_size, "{} pkt size", f.name);
    assert_eq!(pkt.pos, f.pkt_pos, "{} pkt pos", f.name);
    assert_eq!(crc32(pkt.data()), f.pkt_crc, "{} pkt crc", f.name);
    assert_eq!(pkt.flags, pkt_flag::KEY, "{} pkt flags", f.name);
    assert_eq!(pkt.stream_index, 0, "{} pkt stream", f.name);
    assert_eq!(pkt.pts, AV_NOPTS_VALUE, "{} pkt pts", f.name);
    assert_eq!(pkt.dts, AV_NOPTS_VALUE, "{} pkt dts", f.name);
    assert_eq!(pkt.duration, 0, "{} pkt duration", f.name);
}

#[test]
fn oracle_bintext_family() {
    for f in BIN {
        check_bin(f);
    }
}

/// The CRC convention matches ffprobe on a known fixture.
#[test]
fn crc32_matches_ffprobe() {
    let data = load_hex("tests/bintext/basic.bin.hex");
    assert_eq!(crc32(&data), 0xe0e4_d2de);
    assert_eq!(crc32(b""), 0);
}
