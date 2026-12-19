//! Oracle differential for the DSS demuxer (`libavformat/dss.c`) and a
//! decode round trip through the already-ported DSS SP decoder, plus the
//! IFF/DSDIFF demuxer (`libavformat/iff.c`).
//!
//! Fixtures are real DSS files accepted by the system ffmpeg 9.1 (`dss`
//! demuxer, probe score 100).  They were generated with a fixed pseudo-random
//! payload in 512-byte audio blocks (6-byte block header + 506 payload bytes,
//! block header data offset 3 like real files) and one 1024-byte header:
//!
//! - `dss_sp.dss`: DSS SP (codec 0), with author/date/comment metadata.
//! - `dss_sp_seek.dss`: DSS SP whose first block header has the byte-swap
//!   flag (0x80) set, used for the seek/EAGAIN path.
//! - `dss_g723.dss`: G.723.1 (codec 2); the payload cycles through byte
//!   values so all four frame sizes are exercised.
//!
//! The `.txt` sidecars come from `ffprobe -show_format -show_streams
//! -show_packets` (9.1): the stream line, the format metadata tags and one
//! line per packet.  `.pkts` is the concatenation of the packet payloads
//! (`ffmpeg -c copy -f data`), and `.pcm` is the decoded output
//! (`ffmpeg -f s16le`).  `seek_swap.raw` is `ffmpeg -ss 0.05 -c copy -f data`
//! on `dss_sp_seek.dss`.
//!
//! ffprobe's packet `pts` is NOT set by the demuxer: `dss_read_packet`
//! leaves pts/dts at AV_NOPTS_VALUE, and libavformat's `compute_pkt_fields`
//! synthesizes `dts = cur_dts`, `pts = dts`, advancing `cur_dts` by the
//! packet duration.  The tests assert both facts: the port returns
//! AV_NOPTS_VALUE, and the sidecar pts equals `index * duration`.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DSS_SP, AV_CODEC_ID_G723_1,
};
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_codecs_audio::dss_sp::DssSpDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _};
use rustmpeg_formats_dsf::dss::DssDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational};

struct Fixture {
    name: &'static str,
    dss: &'static [u8],
    txt: &'static str,
    pkts: &'static [u8],
    /// Decoded s16le reference (empty when not decoded).
    pcm: &'static [u8],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "dss_sp",
        dss: include_bytes!("data_dss/dss_sp.dss"),
        txt: include_str!("data_dss/dss_sp.txt"),
        pkts: include_bytes!("data_dss/dss_sp.pkts"),
        pcm: include_bytes!("data_dss/dss_sp.pcm"),
    },
    Fixture {
        name: "dss_sp_seek",
        dss: include_bytes!("data_dss/dss_sp_seek.dss"),
        txt: include_str!("data_dss/dss_sp_seek.txt"),
        pkts: include_bytes!("data_dss/dss_sp_seek.pkts"),
        pcm: &[],
    },
    Fixture {
        name: "dss_g723",
        dss: include_bytes!("data_dss/dss_g723.dss"),
        txt: include_str!("data_dss/dss_g723.txt"),
        pkts: include_bytes!("data_dss/dss_g723.pkts"),
        pcm: &[],
    },
];

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let pat = format!(" {key}=");
    let start = line
        .find(&pat)
        .unwrap_or_else(|| panic!("missing {key} in {line:?}"))
        + pat.len();
    let rest = &line[start..];
    let end = rest.find(' ').unwrap_or(rest.len());
    &rest[..end]
}

fn num<T: std::str::FromStr>(line: &str, key: &str) -> T {
    field(line, key)
        .parse()
        .unwrap_or_else(|_| panic!("bad {key} in {line:?}"))
}

fn check(f: &Fixture) {
    let mut lines = f.txt.lines();
    let stream = lines.next().unwrap();
    let mut tags: Vec<(&str, &str)> = Vec::new();
    let mut packets: Vec<&str> = Vec::new();
    for line in lines {
        if let Some(rest) = line.strip_prefix("tag ") {
            tags.push(rest.split_once('=').unwrap());
        } else if line.starts_with("pkt ") {
            packets.push(line);
        }
    }

    assert_eq!(DssDemuxer::new().probe(f.dss), 100, "{}: probe", f.name);

    let mut demux = DssDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dss");
    let mut io = MemoryIo::from_slice(f.dss);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.format_name, "dss");
    assert_eq!(ctx.format_long_name, "Digital Speech Standard (DSS)");

    let st = &ctx.streams[0];
    let codec_id: i32 = num(stream, "codec_id");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}", f.name);
    assert_eq!(st.codecpar.codec_id, codec_id, "{}", f.name);
    assert_eq!(st.codecpar.sample_rate, num::<i32>(stream, "sample_rate"), "{}", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, num::<i32>(stream, "channels"), "{}", f.name);
    assert_eq!(st.codecpar.ch_layout.mask, num::<u64>(stream, "mask"), "{}", f.name);
    let (tb_num, tb_den) = field(stream, "time_base").split_once('/').unwrap();
    assert_eq!(
        st.time_base,
        AVRational::new(tb_num.parse().unwrap(), tb_den.parse().unwrap()),
        "{}",
        f.name
    );
    assert_eq!(st.start_time, 0, "{}", f.name);
    assert_eq!(st.pts_wrap_bits, 64, "{}", f.name);
    // dss_read_header's own bit-rate value (the C int expression for SP);
    // ffprobe's format.bit_rate is later overwritten by core's
    // update_stream_timings (filesize * 8 / duration), so it is not compared.
    let expected_bitrate = if codec_id == AV_CODEC_ID_DSS_SP { 13860 } else { 0 };
    assert_eq!(ctx.bit_rate, expected_bitrate, "{}", f.name);
    assert!(matches!(codec_id, AV_CODEC_ID_DSS_SP | AV_CODEC_ID_G723_1));
    let stream_tb = st.time_base;

    // Metadata is the C strings set by dss_read_metadata_*.
    let mut got_tags: Vec<(String, String)> = Vec::new();
    if let Some(m) = &ctx.metadata {
        for e in m.entries() {
            got_tags.push((e.key.clone(), e.value.clone().unwrap_or_default()));
        }
    }
    let want_tags: Vec<(String, String)> = tags
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    assert_eq!(got_tags, want_tags, "{}: metadata", f.name);

    let par = ctx.streams[0].codecpar.clone();
    let mut dec = DssSpDecoder::new();
    if !f.pcm.is_empty() {
        dec.open(&par).unwrap();
    }
    let mut pcm: Vec<i16> = Vec::new();
    let mut idx = 0usize;
    let mut off = 0usize;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                let line = packets
                    .get(idx)
                    .unwrap_or_else(|| panic!("{}: extra packet {idx}", f.name));
                let size: usize = num(line, "size");
                let duration: i64 = num(line, "duration");
                assert_eq!(p.size(), size, "{} pkt {idx} size", f.name);
                assert_eq!(p.duration, duration, "{} pkt {idx} duration", f.name);
                assert_eq!(p.pos, num::<i64>(line, "pos"), "{} pkt {idx} pos", f.name);
                assert_eq!(p.stream_index, 0, "{} pkt {idx}", f.name);
                assert_eq!(p.time_base, stream_tb, "{} pkt {idx}", f.name);
                // The demuxer never sets timestamps; the sidecar pts is the
                // core-synthesized cur_dts sequence.
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{} pkt {idx} pts", f.name);
                assert_eq!(p.dts, AV_NOPTS_VALUE, "{} pkt {idx} dts", f.name);
                assert_eq!(
                    num::<i64>(line, "pts"),
                    idx as i64 * duration,
                    "{} pkt {idx}: ffprobe pts is cur_dts",
                    f.name
                );
                assert_eq!(
                    p.data(),
                    &f.pkts[off..off + size],
                    "{} pkt {idx} payload",
                    f.name
                );
                off += size;
                idx += 1;
                if !f.pcm.is_empty() {
                    dec.send_packet(Some(&p)).unwrap();
                    while let Ok(frame) = dec.receive_frame() {
                        assert_eq!(frame.nb_samples, 264, "{} pkt {idx}", f.name);
                        pcm.extend(
                            frame
                                .plane(0)
                                .chunks_exact(2)
                                .map(|c| i16::from_le_bytes([c[0], c[1]])),
                        );
                    }
                }
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{}: demux error {e}", f.name),
        }
    }
    assert_eq!(idx, packets.len(), "{}: packet count", f.name);
    assert_eq!(off, f.pkts.len(), "{}: packet bytes", f.name);

    if !f.pcm.is_empty() {
        let want: Vec<i16> = f
            .pcm
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(pcm.len(), want.len(), "{}: decoded sample count", f.name);
        if let Some(i) = pcm.iter().zip(&want).position(|(a, b)| a != b) {
            panic!("{}: first PCM diff at sample {i}: got {} want {}", f.name, pcm[i], want[i]);
        }
    }
}

#[test]
fn dss_oracle_sp() {
    check(&FIXTURES[0]);
}

#[test]
fn dss_oracle_sp_seek_fixture() {
    check(&FIXTURES[1]);
}

#[test]
fn dss_oracle_g723() {
    check(&FIXTURES[2]);
}

/// `dss_read_seek` on the SP stream: `ffprobe -read_intervals 1.0%+0.2`
/// (timestamp 1.0 s -> 11025 in the 1/11025 time base) seeks to byte 2560 and
/// reads from there.  The sidecar holds ffprobe's packet list.
#[test]
fn dss_oracle_seek_sp() {
    let f = &FIXTURES[0];
    let seek_txt = include_str!("data_dss/dss_sp.seek11025.txt");
    let mut lines = seek_txt.lines();
    let head = lines.next().unwrap();
    assert_eq!(head, "seek ts=11025");

    let mut demux = DssDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dss");
    let mut io = MemoryIo::from_slice(f.dss);
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_seek(&mut ctx, &mut io, 11025, false).unwrap();

    let mut n = 0;
    for line in lines {
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.size(), num::<usize>(line, "size"), "seek pkt {n} size");
        assert_eq!(p.duration, num::<i64>(line, "duration"), "seek pkt {n} duration");
        assert_eq!(p.pos, num::<i64>(line, "pos"), "seek pkt {n} pos");
        assert_eq!(p.pts, AV_NOPTS_VALUE);
        n += 1;
    }
    assert!(n > 0, "sidecar has packets");
}

/// `dss_read_seek` onto a block whose header has the byte-swap bit: the swap
/// byte is reset to -1, so the first packet is AVERROR(EAGAIN) (upstream:
/// ffprobe aborts on it, `ffmpeg -ss` retries and drops that packet).  The
/// remaining packets must concatenate to `ffmpeg -ss 0.05 -c copy -f data`.
#[test]
fn dss_oracle_seek_swap_eagain() {
    let f = &FIXTURES[1];
    let mut demux = DssDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dss");
    let mut io = MemoryIo::from_slice(f.dss);
    demux.read_header(&mut ctx, &mut io).unwrap();
    // 0.05 s * 11025 -> 551 (av_rescale NEAR_INF), landing on block 0.
    demux.read_seek(&mut ctx, &mut io, 551, false).unwrap();
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EAGAIN
    );

    let mut all = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => all.extend_from_slice(p.data()),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    assert_eq!(all, include_bytes!("data_dss/seek_swap.raw"));
}

/// A block header with a data offset below the 6-byte block header makes
/// `dss_read_seek` return AVERROR_INVALIDDATA.
#[test]
fn dss_seek_rejects_short_block_header() {
    let mut bad = FIXTURES[0].dss.to_vec();
    // First audio block header (after the 1024-byte file header): h1 = 0.
    bad[1025] = 0;
    let mut demux = DssDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dss");
    let mut io = MemoryIo::from_slice(&bad);
    demux.read_header(&mut ctx, &mut io).unwrap();
    // ts 100 -> seekto 0 -> block 0.
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 100, false).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

/// Non-numeric date field: sscanf gets fewer than six conversions.
#[test]
fn dss_header_rejects_bad_date() {
    let mut bad = FIXTURES[0].dss.to_vec();
    bad[0x32..0x32 + 12].copy_from_slice(b"XXXXXXXXXXXX");
    let mut demux = DssDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dss");
    let mut io = MemoryIo::from_slice(&bad);
    assert_eq!(demux.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
}

/// Unknown audio codec id at 0x2a4 -> AVERROR_PATCHWELCOME.
#[test]
fn dss_header_rejects_unknown_codec() {
    let mut bad = FIXTURES[0].dss.to_vec();
    bad[0x2a4] = 1;
    let mut demux = DssDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dss");
    let mut io = MemoryIo::from_slice(&bad);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );
}

/// A file shorter than the metadata region ends with AVERROR_EOF.
#[test]
fn dss_header_truncated() {
    let short = &FIXTURES[0].dss[..0x100];
    let mut demux = DssDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dss");
    let mut io = MemoryIo::from_slice(short);
    assert_eq!(demux.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

#[test]
fn dss_probe_rejects_non_dss() {
    let mut d = vec![0u8; 8];
    d[0..4].copy_from_slice(&[0x02, b'd', b's', b's']);
    assert_eq!(DssDemuxer::new().probe(&d), 100);
    d[0] = 0x04;
    assert_eq!(DssDemuxer::new().probe(&d), 0);
    assert_eq!(DssDemuxer::new().probe(b"RIFF"), 0);
}

// ---------------------------------------------------------------- IFF

use rustmpeg_codec_core::avcodec::av_get_bits_per_sample;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DST};
use rustmpeg_formats_dsf::iff::IffDemuxer;

/// One IFF/DSDIFF oracle fixture: the file, its ffprobe sidecar and the
/// concatenated packet payloads per stream index.
struct IffFixture {
    name: &'static str,
    data: &'static [u8],
    txt: &'static str,
    stream_pkts: &'static [&'static [u8]],
}

const IFF_FIXTURES: &[IffFixture] = &[
    IffFixture {
        name: "dsd_dff.dff",
        data: include_bytes!("data_iff/dsd_dff.dff"),
        txt: include_str!("data_iff/dsd_dff.dff.txt"),
        stream_pkts: &[include_bytes!("data_iff/dsd_dff.dff.0.pkts")],
    },
    IffFixture {
        name: "dsd_dst.dff",
        data: include_bytes!("data_iff/dsd_dst.dff"),
        txt: include_str!("data_iff/dsd_dst.dff.txt"),
        stream_pkts: &[include_bytes!("data_iff/dsd_dst.dff.0.pkts")],
    },
    IffFixture {
        name: "svx8.iff",
        data: include_bytes!("data_iff/svx8.iff"),
        txt: include_str!("data_iff/svx8.iff.txt"),
        stream_pkts: &[include_bytes!("data_iff/svx8.iff.0.pkts")],
    },
    IffFixture {
        name: "svx8_fib.iff",
        data: include_bytes!("data_iff/svx8_fib.iff"),
        txt: include_str!("data_iff/svx8_fib.iff.txt"),
        stream_pkts: &[include_bytes!("data_iff/svx8_fib.iff.0.pkts")],
    },
    IffFixture {
        name: "maud.iff",
        data: include_bytes!("data_iff/maud.iff"),
        txt: include_str!("data_iff/maud.iff.txt"),
        stream_pkts: &[include_bytes!("data_iff/maud.iff.0.pkts")],
    },
    IffFixture {
        name: "ilbm.iff",
        data: include_bytes!("data_iff/ilbm.iff"),
        txt: include_str!("data_iff/ilbm.iff.txt"),
        stream_pkts: &[include_bytes!("data_iff/ilbm.iff.0.pkts")],
    },
    IffFixture {
        name: "anim.iff",
        data: include_bytes!("data_iff/anim.iff"),
        txt: include_str!("data_iff/anim.iff.txt"),
        stream_pkts: &[
            include_bytes!("data_iff/anim.iff.0.pkts"),
            include_bytes!("data_iff/anim.iff.1.pkts"),
        ],
    },
    IffFixture {
        name: "maud_alaw.iff",
        data: include_bytes!("data_iff/maud_alaw.iff"),
        txt: include_str!("data_iff/maud_alaw.iff.txt"),
        stream_pkts: &[include_bytes!("data_iff/maud_alaw.iff.0.pkts")],
    },
    IffFixture {
        name: "sxhd.iff",
        data: include_bytes!("data_iff/sxhd.iff"),
        txt: include_str!("data_iff/sxhd.iff.txt"),
        stream_pkts: &[include_bytes!("data_iff/sxhd.iff.0.pkts")],
    },
    IffFixture {
        name: "deep.iff",
        data: include_bytes!("data_iff/deep.iff"),
        txt: include_str!("data_iff/deep.iff.txt"),
        stream_pkts: &[include_bytes!("data_iff/deep.iff.0.pkts")],
    },
];

fn tag_u32(s: &str) -> u32 {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

fn check_iff(f: &IffFixture) {
    let mut stream_lines: Vec<&str> = Vec::new();
    let mut fmt_tags: Vec<(String, String)> = Vec::new();
    let mut stream_tags: Vec<(usize, String, String)> = Vec::new();
    let mut pkt_lines: Vec<&str> = Vec::new();
    let mut dst_duration: Option<(usize, i64)> = None;
    for line in f.txt.lines() {
        if line.starts_with("stream ") {
            stream_lines.push(line);
        } else if let Some(rest) = line.strip_prefix("stag ") {
            let (idx, kv) = rest.split_once(' ').unwrap();
            let (k, v) = kv.split_once('=').unwrap();
            stream_tags.push((idx.parse().unwrap(), k.to_string(), v.to_string()));
        } else if let Some(rest) = line.strip_prefix("tag ") {
            let (k, v) = rest.split_once('=').unwrap();
            fmt_tags.push((k.to_string(), v.to_string()));
        } else if line.starts_with("pkt ") {
            pkt_lines.push(line);
        }
    }

    assert_eq!(IffDemuxer::new().probe(f.data), 100, "{}: probe", f.name);
    let mut demux = IffDemuxer::new();
    let mut ctx = AVFormatContext::new("t.iff");
    let mut io = MemoryIo::from_slice(f.data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.format_name, "iff");
    assert_eq!(ctx.format_long_name, "IFF (Interchange File Format)");

    for line in &stream_lines {
        let idx: usize = num(line, "idx");
        let st = &ctx.streams[idx];
        let cid: i32 = num(line, "codec_id");
        let ctype = field(line, "codec_type");
        assert_eq!(st.codecpar.codec_id, cid, "{} stream {idx} codec", f.name);
        assert_eq!(
            st.codecpar.codec_type,
            if ctype == "audio" { AVMEDIA_TYPE_AUDIO } else { AVMEDIA_TYPE_VIDEO },
            "{} stream {idx}",
            f.name
        );
        assert_eq!(st.codecpar.sample_rate, num::<i32>(line, "sample_rate"), "{} s{idx}", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, num::<i32>(line, "channels"), "{} s{idx}", f.name);
        assert_eq!(st.codecpar.ch_layout.mask, num::<u64>(line, "mask"), "{} s{idx}", f.name);
        assert_eq!(st.codecpar.width, num::<i32>(line, "width"), "{} s{idx}", f.name);
        assert_eq!(st.codecpar.height, num::<i32>(line, "height"), "{} s{idx}", f.name);
        let (sn, sd) = field(line, "sar").split_once('/').unwrap();
        assert_eq!(
            st.sample_aspect_ratio,
            AVRational::new(sn.parse().unwrap(), sd.parse().unwrap()),
            "{} s{idx} sar",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, tag_u32(field(line, "tag")), "{} s{idx} tag", f.name);
        assert_eq!(st.codecpar.bit_rate, num::<i64>(line, "bit_rate"), "{} s{idx} bit_rate", f.name);
        assert_eq!(
            st.codecpar.extradata.len() as i64,
            num::<i64>(line, "extradata_size"),
            "{} s{idx} extradata_size",
            f.name
        );

        // Time bases the demuxer sets: avpriv_set_pts_info for audio (and for
        // ANIM video 1/60).  The still-image video stream keeps the AVStream
        // default; ffprobe's 1/90000 there is inferred by
        // avformat_find_stream_info, not by iff.c.
        if ctype == "audio" {
            assert_eq!(st.time_base, AVRational::new(1, st.codecpar.sample_rate), "{} s{idx} tb", f.name);
        } else if f.name == "anim.iff" {
            assert_eq!(st.time_base, AVRational::new(1, 60), "{} s{idx} tb", f.name);
        } else {
            assert_eq!(st.time_base, AVRational::new(0, 1), "{} s{idx} tb", f.name);
        }

        // Only the DSDIFF DST FRTE handler sets a stream duration, and it runs
        // while packets are read (checked after the packet loop); every other
        // ffprobe duration_ts is computed by avformat_find_stream_info.
        if cid == AV_CODEC_ID_DST {
            dst_duration = Some((idx, field(line, "duration_ts").parse::<i64>().unwrap()));
        }
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{} s{idx} duration", f.name);

        if ctype == "audio" {
            let bits = av_get_bits_per_sample(cid);
            assert_eq!(st.codecpar.bits_per_coded_sample, bits, "{} s{idx} bits", f.name);
            assert_eq!(
                st.codecpar.block_align,
                st.codecpar.ch_layout.nb_channels * bits,
                "{} s{idx} block_align",
                f.name
            );
        }
    }

    let mut got_fmt: Vec<(String, String)> = Vec::new();
    if let Some(m) = &ctx.metadata {
        for e in m.entries() {
            got_fmt.push((e.key.clone(), e.value.clone().unwrap_or_default()));
        }
    }
    assert_eq!(got_fmt, fmt_tags, "{}: format metadata", f.name);

    let mut got_st: Vec<(usize, String, String)> = Vec::new();
    for (i, st) in ctx.streams.iter().enumerate() {
        for (k, v) in &st.metadata {
            got_st.push((i, k.clone(), v.clone()));
        }
    }
    assert_eq!(got_st, stream_tags, "{}: stream metadata", f.name);

    let mut offs = vec![0usize; f.stream_pkts.len()];
    let mut n = 0usize;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                let line = pkt_lines
                    .get(n)
                    .unwrap_or_else(|| panic!("{}: extra packet {n}", f.name));
                let sidx = num::<usize>(line, "stream");
                assert_eq!(p.stream_index, sidx as i32, "{} pkt {n}", f.name);
                assert_eq!(p.size(), num::<usize>(line, "size"), "{} pkt {n} size", f.name);
                // iff.c sets a packet duration only for DST frames
                // (sample_rate/75), ANIM video frames (get_anim_duration) and
                // ANIM SBDY audio (data_size/channels).  ffprobe's duration on
                // the other packets comes from core's
                // av_get_audio_frame_duration2 fallback.
                let dur = field(line, "duration");
                let demux_duration: i64 = if ctx.streams[sidx].codecpar.codec_id == AV_CODEC_ID_DST {
                    i64::from(ctx.streams[0].codecpar.sample_rate / 75)
                } else if f.name == "anim.iff" && sidx == 1 {
                    // get_anim_duration is the demuxer's own value here.
                    if dur == "N/A" { 0 } else { dur.parse().unwrap() }
                } else if f.name == "anim.iff" && sidx == 0 {
                    8 // SBDY data size / one channel
                } else {
                    0
                };
                assert_eq!(p.duration, demux_duration, "{} pkt {n} duration", f.name);
                let ppos = field(line, "pos");
                assert_eq!(
                    p.pos,
                    if ppos == "N/A" { -1 } else { ppos.parse().unwrap() },
                    "{} pkt {n} pos",
                    f.name
                );
                // The demuxer never sets timestamps (ffprobe's pts is
                // compute_pkt_fields' cur_dts synthesis).
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{} pkt {n} pts", f.name);
                assert_eq!(p.dts, AV_NOPTS_VALUE, "{} pkt {n} dts", f.name);
                let payload = f.stream_pkts[sidx];
                let off = offs[sidx];
                assert_eq!(p.data(), &payload[off..off + p.size()], "{} pkt {n} payload", f.name);
                offs[sidx] += p.size();
                // KEY flags iff.c sets itself: DST frames, the first ANIM
                // frame (pos 12) and the first video-only packet (pos ==
                // body_pos).  ffprobe marks more packets key because core sets
                // AV_PKT_FLAG_KEY for intra-only codecs.
                let body_pos = f
                    .data
                    .windows(4)
                    .position(|w| w == b"BODY")
                    .map(|i| i as i64 + 8);
                let video_only = ctx.streams.len() == 1
                    && ctx.streams[0].codecpar.codec_type == AVMEDIA_TYPE_VIDEO;
                let want_key = ctx.streams[sidx].codecpar.codec_id == AV_CODEC_ID_DST
                    || (f.name == "anim.iff" && sidx == 1 && p.pos == 12)
                    || (video_only && Some(p.pos) == body_pos);
                assert_eq!(
                    p.flags,
                    if want_key { rustmpeg_util::pkt_flag::KEY } else { 0 },
                    "{} pkt {n} flags",
                    f.name
                );
                n += 1;
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{}: demux error {e}", f.name),
        }
    }
    assert_eq!(n, pkt_lines.len(), "{}: packet count", f.name);
    for (i, o) in offs.iter().enumerate() {
        assert_eq!(*o, f.stream_pkts[i].len(), "{}: stream {i} payload bytes", f.name);
    }
    if let Some((idx, d)) = dst_duration {
        assert_eq!(ctx.streams[idx].duration, d, "{}: DST FRTE duration", f.name);
    }
}


#[test]
fn iff_oracle_dsd_dff() {
    check_iff(&IFF_FIXTURES[0]);
}

#[test]
fn iff_oracle_dsd_dst() {
    check_iff(&IFF_FIXTURES[1]);
}

#[test]
fn iff_oracle_svx8() {
    check_iff(&IFF_FIXTURES[2]);
}

#[test]
fn iff_oracle_svx8_fib() {
    check_iff(&IFF_FIXTURES[3]);
}

#[test]
fn iff_oracle_maud() {
    check_iff(&IFF_FIXTURES[4]);
}

#[test]
fn iff_oracle_ilbm() {
    check_iff(&IFF_FIXTURES[5]);
}

#[test]
fn iff_oracle_anim() {
    check_iff(&IFF_FIXTURES[6]);
}

/// Upstream returns the literal -1 for an unknown 8SVX compression method.
#[test]
fn iff_header_rejects_unknown_svx8_compression() {
    let mut bad = IFF_FIXTURES[2].data.to_vec();
    // VHDR sCompression byte: FORM(12) + VHDR chunk header(8) + 12 + ctOctave.
    bad[35] = 9;
    let mut demux = IffDemuxer::new();
    let mut ctx = AVFormatContext::new("t.iff");
    let mut io = MemoryIo::from_slice(&bad);
    assert_eq!(demux.read_header(&mut ctx, &mut io).unwrap_err(), -1);
}

/// Unknown DSDIFF compression id -> AVERROR_PATCHWELCOME.
#[test]
fn iff_header_rejects_unknown_dsd_compression() {
    let mut bad = IFF_FIXTURES[0].data.to_vec();
    let pos = bad.windows(4).position(|w| w == b"CMPR").unwrap();
    bad[pos + 12..pos + 16].copy_from_slice(b"XYZ ");
    let mut demux = IffDemuxer::new();
    let mut ctx = AVFormatContext::new("t.iff");
    let mut io = MemoryIo::from_slice(&bad);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );
}

/// A FORM with both an audio (VHDR) and a video (BMHD) stream is rejected by
/// the post-loop check unless the form is ANIM.
#[test]
fn iff_header_rejects_audio_and_video() {
    let mut body = Vec::new();
    body.extend_from_slice(b"VHDR");
    body.extend_from_slice(&20u32.to_be_bytes());
    body.extend_from_slice(&[0u8; 20]);
    body.extend_from_slice(b"BMHD");
    body.extend_from_slice(&20u32.to_be_bytes());
    body.extend_from_slice(&[0u8; 20]);
    let mut file = Vec::new();
    file.extend_from_slice(b"FORM");
    file.extend_from_slice(&(body.len() as u32 + 4).to_be_bytes());
    file.extend_from_slice(b"8SVX");
    file.extend_from_slice(&body);
    let mut demux = IffDemuxer::new();
    let mut ctx = AVFormatContext::new("t.iff");
    let mut io = MemoryIo::from_slice(&file);
    assert_eq!(demux.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn iff_probe_rejects_unknown_forms() {
    let mut d = vec![0u8; 16];
    d[0..4].copy_from_slice(b"FORM");
    d[8..12].copy_from_slice(b"WAVE");
    assert_eq!(IffDemuxer::new().probe(&d), 0);
    d[0..4].copy_from_slice(b"RIFF");
    assert_eq!(IffDemuxer::new().probe(&d), 0);
}

/// `parse_dsd_prop`'s ABSS chunk: hour/min/sec and the 32-bit sample count
/// become `absolute_start_time`, formatted exactly like C's
/// `snprintf(abss, sizeof(abss) == 24, "%02dh:%02dm:%02ds:%d", ...)` - i.e.
/// truncated to 23 bytes.
///
/// The chunk is appended to the PROP payload of `dsd_dff.dff` (PROP size
/// updated) with hour=65535, min=255, sec=255, sample=0x80000000.
/// Oracle: `ffprobe -show_streams` on the patched file prints
/// `TAG:absolute_start_time=65535h:255m:255s:-21474` (and the unchanged
/// `TAG:comment_time=2028-01-01 01:01`).
#[test]
fn iff_abss_metadata_truncates_like_snprintf() {
    let data = IFF_FIXTURES[0].data;
    let prop = data.windows(4).position(|w| w == b"PROP").unwrap();
    let prop_size = u64::from_be_bytes(data[prop + 4..prop + 12].try_into().unwrap());
    let prop_end = prop + 12 + prop_size as usize;

    let mut abss = Vec::new();
    abss.extend_from_slice(b"ABSS");
    abss.extend_from_slice(&8u64.to_be_bytes());
    abss.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0x80, 0, 0, 0]);

    let mut patched = Vec::new();
    patched.extend_from_slice(&data[..prop_end]);
    patched.extend_from_slice(&abss);
    patched.extend_from_slice(&data[prop_end..]);
    patched[prop + 4..prop + 12]
        .copy_from_slice(&(prop_size + abss.len() as u64).to_be_bytes());
    // Keep the outer FRM8 chunk size consistent (the demuxer skips it).
    let frm8_size = u64::from_be_bytes(patched[4..12].try_into().unwrap());
    patched[4..12].copy_from_slice(&(frm8_size + abss.len() as u64).to_be_bytes());

    let mut demux = IffDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dff");
    let mut io = MemoryIo::from_slice(&patched);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].metadata,
        vec![
            (
                "absolute_start_time".to_string(),
                "65535h:255m:255s:-21474".to_string()
            ),
            ("comment_time".to_string(), "2028-01-01 01:01".to_string()),
        ]
    );
    // The audio packets are unaffected: still the DSD body.
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.stream_index, 0);
    assert_eq!(p.size(), 3000);
}

#[test]
fn iff_oracle_maud_alaw() {
    check_iff(&IFF_FIXTURES[7]);
}

#[test]
fn iff_oracle_sxhd() {
    check_iff(&IFF_FIXTURES[8]);
}

#[test]
fn iff_oracle_deep() {
    check_iff(&IFF_FIXTURES[9]);
}

/// The 41-byte IFF video extradata prefix written by iff_read_header for the
/// ILBM fixture (ffprobe only exposes its size, 47 = 41 + 6-byte CMAP).
#[test]
fn iff_ilbm_extradata_layout() {
    let f = &IFF_FIXTURES[5];
    let mut demux = IffDemuxer::new();
    let mut ctx = AVFormatContext::new("t.iff");
    let mut io = MemoryIo::from_slice(f.data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let e = &ctx.streams[0].codecpar.extradata;
    assert_eq!(e.len(), 47);
    assert_eq!(&e[0..2], &[0, 41]); // extradata size prefix
    assert_eq!(e[2], 0); // bitmap compression
    assert_eq!(e[3], 4); // bpp (planes)
    assert_eq!(e[4], 4); // HAM hold bits (bpp <= 6)
    assert_eq!(e[5], 1); // Extra HalfBrite
    assert_eq!(&e[6..8], &[0, 3]); // transparency, big endian
    assert_eq!(e[8], 0); // masking
    assert_eq!(&e[9..41], (0u8..32).collect::<Vec<_>>().as_slice()); // TVDC table
    assert_eq!(&e[41..47], &[0, 0, 0, 255, 0, 0]); // CMAP palette
}
