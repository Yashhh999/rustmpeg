//! Oracle tests for the xWMA demuxer (`libavformat/xwma.c`, FFmpeg 9.1).
//!
//! FFmpeg has no xWMA muxer, so the fixtures were built by re-wrapping a
//! WMAv2/WMAPro payload muxed by the system FFmpeg 9.1 into RIFF/XWMA
//! (`fmt ` + optional `fact`/`dpds` + `data`). Every expectation below was
//! then read back from the system `ffprobe` 9.1 on the finished fixture:
//!
//! | fixture                  | ffprobe 9.1 result                                     |
//! |--------------------------|--------------------------------------------------------|
//! | `xwma_wmav2.xwma`         | wmav2, 44100 Hz mono, duration_ts 43008 (dpds)          |
//! | `xwma_wmav2_nodpds.xwma`  | wmav2, 44100 Hz mono, duration_ts 44993 (bit rate)      |
//! | `xwma_wmav2_fakebr.xwma`  | wmav2, 22050 Hz mono, bit_rate 20000 (from 192000)      |
//! | `xwma_wmapro.xwma`       | wmapro, 48000 Hz 6 ch, duration_ts 16324                |
//!
//! The payload of all four is the same 22 x 371-byte WMA data; `ffmpeg -i
//! xwma_wmav2.xwma -c copy -f md5 -` prints
//! `088525d6355cd16745f99003c5856ed3`, the MD5 asserted for the demuxed
//! packets. ffprobe's per-packet pts/duration/keyframe flags come from
//! `avformat_find_stream_info`, not from the demuxer: xWMA packets are plain
//! `av_get_packet` reads (no timestamps, no flags), which the tests pin too.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_asf::riff::mktag;
use rustmpeg_formats_asf::xwma::{XwmaDemuxer, AVPROBE_SCORE_MAX};
use rustmpeg_util::{av_md5_digest, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

fn demux(data: &[u8]) -> Result<(AVFormatContext, Vec<AVPacket>), i32> {
    let mut d = XwmaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.xwma");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io)?;
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected demux error");
                break;
            }
        }
    }
    Ok((ctx, pkts))
}

fn demux_err(data: &[u8]) -> i32 {
    let mut d = XwmaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.xwma");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).expect_err("header must fail")
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// The `data` chunk payload of a RIFF file (walks the chunk list).
fn data_payload(file: &[u8]) -> &[u8] {
    let mut off = 12usize;
    loop {
        let size = u32::from_le_bytes(file[off + 4..off + 8].try_into().unwrap()) as usize;
        if &file[off..off + 4] == b"data" {
            return &file[off + 8..off + 8 + size];
        }
        off += 8 + size + (size & 1);
    }
}

struct Expect {
    name: &'static str,
    data: &'static [u8],
    codec_id: i32,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    bits_per_coded_sample: i32,
    bit_rate: i64,
    duration: i64,
    data_start: i64,
    extradata: &'static [u8],
}

const WMAV2_EXTRA: &[u8] = &[0, 0, 0, 0, 31, 0];
const WMAPRO_EXTRA: &[u8] = &[
    24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 224, 0, 0, 0,
];

const FIXTURES: &[Expect] = &[
    Expect {
        name: "xwma_wmav2",
        data: include_bytes!("fixtures/xwma_wmav2.xwma"),
        codec_id: 402, // AV_CODEC_ID_WMAV2
        codec_tag: 0x0161,
        sample_rate: 44100,
        channels: 1,
        bits_per_coded_sample: 16,
        bit_rate: 64000,
        duration: 43008,
        data_start: 154,
        extradata: WMAV2_EXTRA,
    },
    Expect {
        name: "xwma_wmav2_nodpds",
        data: include_bytes!("fixtures/xwma_wmav2_nodpds.xwma"),
        codec_id: 402,
        codec_tag: 0x0161,
        sample_rate: 44100,
        channels: 1,
        bits_per_coded_sample: 16,
        bit_rate: 64000,
        duration: 44993,
        data_start: 46,
        extradata: WMAV2_EXTRA,
    },
    Expect {
        name: "xwma_wmav2_fakebr",
        data: include_bytes!("fixtures/xwma_wmav2_fakebr.xwma"),
        codec_id: 402,
        codec_tag: 0x0161,
        sample_rate: 22050,
        channels: 1,
        bits_per_coded_sample: 16,
        bit_rate: 20000,
        duration: 43008,
        data_start: 142,
        extradata: WMAV2_EXTRA,
    },
    Expect {
        name: "xwma_wmapro",
        data: include_bytes!("fixtures/xwma_wmapro.xwma"),
        codec_id: 431, // AV_CODEC_ID_WMAPRO
        codec_tag: 0x0162,
        sample_rate: 48000,
        channels: 6,
        bits_per_coded_sample: 24,
        bit_rate: 192000,
        duration: 16324,
        data_start: 46,
        extradata: WMAPRO_EXTRA,
    },
];

/// Stream parameters and raw packets against the ffprobe 9.1 results.
#[test]
fn demux_fixtures_match_ffprobe() {
    for f in FIXTURES {
        let (ctx, pkts) = demux(f.data).unwrap_or_else(|e| panic!("{}: {e}", f.name));
        assert_eq!(ctx.streams.len(), 1, "{}", f.name);
        let st = &ctx.streams[0];
        let par = &st.codecpar;
        assert_eq!(par.codec_id, f.codec_id, "{} codec id", f.name);
        assert_eq!(par.codec_tag, f.codec_tag, "{} codec tag", f.name);
        assert_eq!(par.sample_rate, f.sample_rate, "{} sample rate", f.name);
        assert_eq!(par.ch_layout.nb_channels, f.channels, "{} channels", f.name);
        assert_eq!(
            par.bits_per_coded_sample, f.bits_per_coded_sample,
            "{} bits_per_coded_sample",
            f.name
        );
        assert_eq!(par.block_align, 371, "{} block align", f.name);
        assert_eq!(par.bit_rate, f.bit_rate, "{} bit rate", f.name);
        assert_eq!(par.extradata, f.extradata, "{} extradata", f.name);
        assert_eq!(st.duration, f.duration, "{} duration_ts", f.name);
        assert_eq!(
            st.time_base,
            rustmpeg_util::AVRational::new(1, f.sample_rate),
            "{} time base",
            f.name
        );
        assert_eq!(st.pts_wrap_bits, 64, "{} pts_wrap_bits", f.name);

        assert_eq!(pkts.len(), 22, "{} packet count", f.name);
        for (i, p) in pkts.iter().enumerate() {
            assert_eq!(p.size(), 371, "{} pkt {i} size", f.name);
            assert_eq!(p.pos, f.data_start + i as i64 * 371, "{} pkt {i} pos", f.name);
            assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
            // av_get_packet sets no timestamps or flags.
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{} pkt {i} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{} pkt {i} dts", f.name);
            assert_eq!(p.duration, 0, "{} pkt {i} duration", f.name);
            assert_eq!(p.flags, 0, "{} pkt {i} flags", f.name);
        }

        // ffmpeg -i <fixture> -c copy -f md5 - == 088525...
        let all: Vec<u8> = pkts.iter().flat_map(|p| p.data().to_vec()).collect();
        assert_eq!(
            av_md5_digest(&all),
            hex("088525d6355cd16745f99003c5856ed3").as_slice(),
            "{} payload md5",
            f.name
        );
        // ffprobe per-packet data_hash of the first/last packet.
        assert_eq!(
            av_md5_digest(pkts[0].data()),
            hex("d3b7ee069ebf82495b58ef38c7538190").as_slice(),
            "{} first pkt md5",
            f.name
        );
        assert_eq!(
            av_md5_digest(pkts[21].data()),
            hex("5191847dd9da3d428163a09b6c4aa48a").as_slice(),
            "{} last pkt md5",
            f.name
        );
    }
}

#[test]
fn probe_scores_are_upstream() {
    let d = XwmaDemuxer::new();
    assert_eq!(d.probe(b"RIFF\x00\x00\x00\x00XWMA"), AVPROBE_SCORE_MAX);
    assert_eq!(d.probe(b"RIFF\x00\x00\x00\x00WAVE"), 0);
    assert_eq!(d.probe(b"RIFX\x00\x00\x00\x00XWMA"), 0);
    assert_eq!(d.probe(b"RIFF"), 0);
    assert_eq!(d.probe(b""), 0);
    assert_eq!(d.name(), "xwma");
    assert_eq!(d.long_name(), "Microsoft xWMA");
}

/// The dpds table becomes `st->internal->index_entries`: pos is the start of
/// the next block, timestamp is the cumulative decoded sample count.
/// `av_add_index_entry` merges equal timestamps (the later position wins), so
/// the last two dpds values - the last packet decodes no more samples - leave
/// 21 entries, not 22.
#[test]
fn dpds_builds_index_entries() {
    let mut d = XwmaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.xwma");
    let mut io = MemoryIo::from_slice(FIXTURES[0].data);
    d.read_header(&mut ctx, &mut io).unwrap();
    let entries = d.seek_points();
    assert_eq!(entries.len(), 21);
    for (i, e) in entries.iter().take(20).enumerate() {
        assert_eq!(e.pos, 154 + (i as i64 + 1) * 371, "entry {i} pos");
        // dpds[i] = min((i+1)*4096, 21*2048*2), bytes_per_sample = 2.
        assert_eq!(e.timestamp, (i as i64 + 1) * 2048, "entry {i} timestamp");
        assert_eq!(e.size, 371, "entry {i} size");
        assert_eq!(e.flags, 1, "entry {i} keyframe flag");
        assert_eq!(e.min_distance, 0, "entry {i} min_distance");
    }
    // The 22nd dpds value repeats the 21st timestamp, so it overwrote entry
    // 20 with the position at the end of the data chunk.
    assert_eq!(entries[20].timestamp, 43008);
    assert_eq!(entries[20].pos, 154 + 22 * 371);
}

#[test]
fn seek_uses_the_dpds_index() {
    let mut d = XwmaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.xwma");
    let mut io = MemoryIo::from_slice(FIXTURES[0].data);
    d.read_header(&mut ctx, &mut io).unwrap();
    let reference = {
        let mut d2 = XwmaDemuxer::new();
        let mut c2 = AVFormatContext::new("in.xwma");
        let mut io2 = MemoryIo::from_slice(FIXTURES[0].data);
        d2.read_header(&mut c2, &mut io2).unwrap();
        let mut v = Vec::new();
        while let Ok(p) = d2.read_packet(&mut c2, &mut io2) {
            v.push(p);
        }
        v
    };

    // 0.5 s = 22050 samples: the last entry <= 22050 is entry 9 (20480).
    d.read_seek(&mut ctx, &mut io, 22050, false).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 154 + 10 * 371);
    assert_eq!(p.data(), reference[10].data());

    // Seeking to 0 hits the C generic-seek corner: the first entry is at
    // 2048, and a backward search returns -1.
    assert_eq!(d.read_seek(&mut ctx, &mut io, 0, false), Err(-1));

    // Byte seek: clamp is not needed inside the payload; the next read starts
    // exactly there (a raw block read, so it can span packet boundaries).
    let target = 154 + 3 * 371 + 5;
    d.read_seek(&mut ctx, &mut io, target, true).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, target);
    assert_eq!(p.size(), 371);
    let payload = data_payload(FIXTURES[0].data);
    let off = (target - 154) as usize;
    assert_eq!(p.data(), &payload[off..off + 371]);

    // Same seek target as `-ss 0.5` (22050 samples): the remaining payload
    // must match the CLI exactly. `ffmpeg -ss 0.5 -i xwma_wmav2.xwma -c copy
    // -f md5 -` prints faab9e3afca1a022a66035cbc37c39d2.
    d.read_seek(&mut ctx, &mut io, 22050, false).unwrap();
    let mut rest = Vec::new();
    while let Ok(p) = d.read_packet(&mut ctx, &mut io) {
        rest.extend_from_slice(p.data());
    }
    assert_eq!(
        av_md5_digest(&rest),
        hex("faab9e3afca1a022a66035cbc37c39d2").as_slice()
    );
}

#[test]
fn seek_without_dpds_fails_like_generic_seek() {
    let mut d = XwmaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.xwma");
    let mut io = MemoryIo::from_slice(FIXTURES[1].data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert!(d.seek_points().is_empty());
    assert_eq!(d.read_seek(&mut ctx, &mut io, 1000, false), Err(-1));
}

// ---------------------------------------------------------------------------
// Synthetic edge cases (same payload, hand-built RIFF headers)
// ---------------------------------------------------------------------------

fn chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = tag.to_vec();
    v.extend_from_slice(&(body.len() as u32).to_le_bytes());
    v.extend_from_slice(body);
    if body.len() & 1 != 0 {
        v.push(0);
    }
    v
}

fn fmt_body(
    tag: u16,
    channels: u16,
    sample_rate: u32,
    avg_bytes: u32,
    block_align: u16,
    bits: u16,
    cb: Option<&[u8]>,
) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&tag.to_le_bytes());
    v.extend_from_slice(&channels.to_le_bytes());
    v.extend_from_slice(&sample_rate.to_le_bytes());
    v.extend_from_slice(&avg_bytes.to_le_bytes());
    v.extend_from_slice(&block_align.to_le_bytes());
    v.extend_from_slice(&bits.to_le_bytes());
    if let Some(cb) = cb {
        v.extend_from_slice(&(cb.len() as u16).to_le_bytes());
        v.extend_from_slice(cb);
    }
    v
}

fn default_fmt() -> Vec<u8> {
    fmt_body(0x161, 1, 44100, 8000, 371, 16, Some(&[]))
}

fn xwma_file(fmt: &[u8], chunks: &[Vec<u8>], data: &[u8], data_size: Option<u32>) -> Vec<u8> {
    let mut body = b"XWMA".to_vec();
    body.extend_from_slice(&chunk(b"fmt ", fmt));
    for c in chunks {
        body.extend_from_slice(c);
    }
    let mut d = b"data".to_vec();
    d.extend_from_slice(&data_size.unwrap_or(data.len() as u32).to_le_bytes());
    d.extend_from_slice(data);
    body.extend_from_slice(&d);
    let mut v = b"RIFF".to_vec();
    v.extend_from_slice(&(body.len() as u32).to_le_bytes());
    v.extend_from_slice(&body);
    v
}

fn payload() -> Vec<u8> {
    data_payload(FIXTURES[0].data).to_vec()
}

fn dpds_table() -> Vec<u8> {
    let mut v = Vec::new();
    for i in 0..22u32 {
        v.extend_from_slice(&(std::cmp::min((i + 1) * 4096, 21 * 2048 * 2)).to_le_bytes());
    }
    v
}

#[test]
fn invalid_headers() {
    let p = payload();

    // not RIFF / not XWMA / no fmt chunk
    assert_eq!(demux_err(b"RIFF\x00\x00\x00\x00WAVE"), AVERROR_INVALIDDATA);
    assert_eq!(demux_err(b"RIFX\x00\x00\x00\x00XWMA"), AVERROR_INVALIDDATA);
    let no_fmt = {
        let mut body = b"XWMA".to_vec();
        body.extend_from_slice(&chunk(b"data", &p));
        let mut v = b"RIFF".to_vec();
        v.extend_from_slice(&(body.len() as u32).to_le_bytes());
        v.extend_from_slice(&body);
        v
    };
    assert_eq!(demux_err(&no_fmt), AVERROR_INVALIDDATA);

    // fmt shorter than 14 bytes
    assert_eq!(
        demux_err(&xwma_file(&fmt_body(0x161, 1, 44100, 8000, 371, 16, None)[..12], &[], &p, None)),
        AVERROR_INVALIDDATA
    );

    // invalid channel count (0)
    assert_eq!(
        demux_err(&xwma_file(&fmt_body(0x161, 0, 44100, 8000, 371, 16, Some(&[])), &[], &p, None)),
        AVERROR_INVALIDDATA
    );
    // invalid bits_per_coded_sample (0 and 65)
    for bits in [0u16, 65] {
        assert_eq!(
            demux_err(&xwma_file(
                &fmt_body(0x161, 1, 44100, 8000, 371, bits, Some(&[])),
                &[],
                &p,
                None
            )),
            AVERROR_INVALIDDATA,
            "bits {bits}"
        );
    }
}

#[test]
fn dpds_error_paths() {
    let p = payload();
    let fmt = default_fmt();

    // two dpds chunks
    let two = [
        chunk(b"dpds", &dpds_table()),
        chunk(b"dpds", &dpds_table()),
    ];
    assert_eq!(
        demux_err(&xwma_file(&fmt, &two, &p, None)),
        AVERROR_INVALIDDATA
    );

    // empty dpds chunk
    assert_eq!(
        demux_err(&xwma_file(&fmt, &[chunk(b"dpds", &[])], &p, None)),
        AVERROR_INVALIDDATA
    );

    // bytes_per_sample == 0: 1 channel and 1 bit -> (1*1)>>3 == 0
    assert_eq!(
        demux_err(&xwma_file(
            &fmt_body(0x161, 1, 44100, 8000, 371, 1, Some(&[])),
            &[chunk(b"dpds", &dpds_table())],
            &p,
            None
        )),
        AVERROR_INVALIDDATA
    );

    // dpds size not divisible by 4: floor(size/4) entries are used and the
    // rest is skipped; the data chunk is still found and the duration uses
    // the last complete entry.
    let mut odd = dpds_table();
    odd.extend_from_slice(&[0xAA, 0xBB]);
    let (ctx, pkts) = demux(&xwma_file(&fmt, &[chunk(b"dpds", &odd)], &p, None)).unwrap();
    assert_eq!(ctx.streams[0].duration, 43008);
    assert_eq!(pkts.len(), 22);

    // truncated dpds entry: EOF inside the table -> INVALIDDATA
    let truncated = {
        let mut f = xwma_file(&fmt, &[chunk(b"dpds", &dpds_table())], &p, None);
        // cut the file inside the dpds body
        f.truncate(12 + 8 + 18 + 8 + 40);
        f
    };
    assert_eq!(demux_err(&truncated), AVERROR_INVALIDDATA);

    // file ends right after fmt: the chunk loop reads tag/size 0 at EOF and
    // returns AVERROR_EOF (avio_skip(0) does not clear the EOF flag, so it
    // cannot spin).
    let mut no_chunks = xwma_file(&fmt, &[], &p, None);
    no_chunks.truncate(12 + 8 + 18);
    assert_eq!(demux_err(&no_chunks), AVERROR_EOF);
}

#[test]
fn data_chunk_edge_cases() {
    let p = payload();
    let fmt = default_fmt();

    // data size 0 -> data_end = INT64_MAX: read to EOF
    let (_, pkts) = demux(&xwma_file(&fmt, &[], &p, Some(0))).unwrap();
    assert_eq!(pkts.len(), 22);

    // data size larger than the file: 22 full packets, then av_get_packet
    // hits EOF (empty read -> AVERROR_EOF).
    let (_, pkts) = demux(&xwma_file(&fmt, &[], &p, Some(p.len() as u32 + 100))).unwrap();
    assert_eq!(pkts.len(), 22);
    assert!(pkts.iter().all(|p| p.size() == 371));

    // block_align 0 -> the 2230-byte default block size, capped by the data end
    let fmt_ba0 = fmt_body(0x161, 1, 44100, 8000, 0, 16, Some(&[]));
    let (_, pkts) = demux(&xwma_file(&fmt_ba0, &[], &p, None)).unwrap();
    let sizes: Vec<usize> = pkts.iter().map(AVPacket::size).collect();
    assert_eq!(sizes, vec![2230, 2230, 2230, 1472]);

    // no dpds and no bit rate -> duration stays AV_NOPTS_VALUE
    let fmt_nobr = fmt_body(0x161, 1, 44100, 0, 371, 16, Some(&[]));
    let (ctx, _) = demux(&xwma_file(&fmt_nobr, &[], &p, None)).unwrap();
    assert_eq!(ctx.streams[0].duration, AV_NOPTS_VALUE);
}

#[test]
fn unexpected_codecs_and_extradata_are_kept() {
    let p = payload();

    // PCM tag: avpriv_request_sample only, no fake extradata is installed.
    let fmt_pcm = fmt_body(0x0001, 1, 44100, 88200, 371, 16, Some(&[]));
    let (ctx, pkts) = demux(&xwma_file(&fmt_pcm, &[], &p, None)).unwrap();
    assert!(ctx.streams[0].codecpar.extradata.is_empty());
    assert_eq!(pkts.len(), 22);

    // WMAv2 with extradata already in the fmt chunk: kept as-is.
    let fmt_extra = fmt_body(0x161, 1, 44100, 8000, 371, 16, Some(&[1, 2, 3, 4, 5, 6]));
    let (ctx, _) = demux(&xwma_file(&fmt_extra, &[], &p, None)).unwrap();
    assert_eq!(ctx.streams[0].codecpar.extradata, vec![1, 2, 3, 4, 5, 6]);
}

/// `mktag` is re-exported from riff; sanity check the test builder agrees
/// with the demuxer's tag comparisons.
#[test]
fn tags_match_demuxer_constants() {
    assert_eq!(mktag(b'R', b'I', b'F', b'F'), u32::from_le_bytes(*b"RIFF"));
    assert_eq!(mktag(b'X', b'W', b'M', b'A'), u32::from_le_bytes(*b"XWMA"));
}
