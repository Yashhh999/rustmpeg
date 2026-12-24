//! Oracle differential for the TTA edge cases recorded by the release/9.1
//! audit of `libavformat/tta.c` and `libavformat/ttaenc.c`.
//!
//! Every expectation below was produced with system ffmpeg/ffprobe 9.1 on
//! files derived from `tests/data/tta_mono.tta` (a real `-c:a tta` output):
//!
//! * short reads: `av_get_packet()` keeps the bytes read and sets
//!   `AV_PKT_FLAG_CORRUPT`, a read that returns nothing is `AVERROR_EOF`
//!   (`ffprobe -show_entries packet=pts,duration,size,pos,flags`).
//! * `av_add_index_entry()` rejects seek-table sizes outside
//!   `[0, 0x3FFFFFFF]` with `AVERROR(EINVAL)` (`ffprobe`: "Invalid
//!   argument"), while `0x3FFFFFFF` is accepted and only the table CRC
//!   fails.
//! * a missing seek-table CRC reads as zero bytes and fails the CRC check
//!   (`ffprobe`: "Seek table CRC error").
//! * the 14-byte TTA header plus the 4-byte sample count and two CRC32s
//!   are the whole output of an empty mux (`ffmpeg ... -t 0 -c:a tta
//!   -fflags +bitexact`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_TTA, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_tta::{TtaDemuxer, TtaMuxer};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AvCrcId, av_crc, av_crc_get_table, pkt_flag,
};

const MONO: &[u8] = include_bytes!("data/tta_mono.tta");
/// `tta_mono.tta` is a single frame: 22-byte header, one seek-table entry
/// and its CRC, then the 7562-byte payload (7592 bytes in total).
const DATA_OFFSET: usize = 30;

fn open(data: &[u8]) -> Result<(TtaDemuxer, AVFormatContext, MemoryIo), i32> {
    let mut demux = TtaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.tta");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io)?;
    Ok((demux, ctx, io))
}

/// Recompute the TTA header CRC32 (`IEEE_LE`, init/xorout all-ones) after
/// patching header bytes 0..18.
fn fix_header_crc(d: &mut [u8]) {
    let tab = av_crc_get_table(AvCrcId::Crc32IeeeLe).unwrap();
    let crc = av_crc(tab, u32::MAX, &d[..18]) ^ u32::MAX;
    d[18..22].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn tta_truncated_payload_short_read_is_corrupt() {
    // ffprobe 9.1 on tta_mono.tta minus its last 10 bytes:
    //   0,17640,7552,30,K_C
    let data = &MONO[..MONO.len() - 10];
    let (mut demux, mut ctx, mut io) = open(data).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.pts, 0);
    assert_eq!(pkt.dts, 0);
    assert_eq!(pkt.duration, 17_640);
    assert_eq!(pkt.size(), 7_552);
    assert_eq!(pkt.pos, i64::try_from(DATA_OFFSET).unwrap());
    assert_ne!(pkt.flags & pkt_flag::KEY, 0);
    assert_ne!(pkt.flags & pkt_flag::CORRUPT, 0);
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}

#[test]
fn tta_missing_payload_returns_eof() {
    // The header and seek table survive, the payload does not: ffprobe 9.1
    // lists no packet and exits 0.
    let data = &MONO[..DATA_OFFSET];
    let (mut demux, mut ctx, mut io) = open(data).unwrap();
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}

#[test]
fn tta_missing_seek_table_crc_is_invalid() {
    // avio_rl32() at EOF returns 0, which does not match the table CRC.
    // ffprobe 9.1: "Seek table CRC error", invalid data.
    assert_eq!(open(&MONO[..26]).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_truncated_seek_table_is_invalid() {
    // avio_feof() after the size read -> AVERROR_INVALIDDATA.
    assert_eq!(open(&MONO[..24]).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_short_header_reads() {
    // ffio_read_size() maps every shortfall - a partial header and the
    // zero-bytes-at-EOF case (avio_read returns AVERROR_EOF there) - to
    // AVERROR_INVALIDDATA.  ffprobe 9.1 reports "Invalid data found when
    // processing input" for the 21-byte prefix (the probe accepts it).
    assert_eq!(open(&[]).unwrap_err(), AVERROR_INVALIDDATA);
    assert_eq!(open(&MONO[..1]).unwrap_err(), AVERROR_INVALIDDATA);
    assert_eq!(open(&MONO[..21]).unwrap_err(), AVERROR_INVALIDDATA);
    assert_eq!(open(&MONO[..22]).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_oversized_frame_size_is_einval() {
    // av_add_index_entry(): `if (size < 0 || size > 0x3FFFFFFF) return
    // AVERROR(EINVAL);` and tta.c stores the uint32_t seek-table value in an
    // int.  ffprobe 9.1 on the patched files: "Invalid argument".
    for size in [0x4000_0000u32, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF] {
        let mut data = MONO.to_vec();
        data[22..26].copy_from_slice(&size.to_le_bytes());
        assert_eq!(open(&data).unwrap_err(), -22, "size {size:#x}");
    }
    // The bound is inclusive: 0x3FFFFFFF passes the index check and the
    // stale table CRC is what fails (ffprobe: "Seek table CRC error").
    let mut data = MONO.to_vec();
    data[22..26].copy_from_slice(&0x3FFF_FFFFu32.to_le_bytes());
    assert_eq!(open(&data).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_seek_table_error_order_eof_vs_einval() {
    // Two-frame header (2 * 46080 samples) with a truncated seek table.
    // Upstream checks `avio_feof(pb)` inside the loop right after reading
    // each entry and only then calls av_add_index_entry (which validates the
    // size), so an oversized entry followed by a missing one yields EINVAL,
    // while a valid entry followed by a missing one yields INVALIDDATA.
    let mut header = MONO[..22].to_vec();
    header[14..18].copy_from_slice(&(2u32 * 46_080).to_le_bytes());
    fix_header_crc(&mut header);

    // Entry 0 = 0x40000000 (oversized), entry 1 missing -> EINVAL wins.
    let mut data = header.clone();
    data.extend_from_slice(&0x4000_0000u32.to_le_bytes());
    assert_eq!(open(&data).unwrap_err(), -22);

    // Entry 0 valid, entry 1 missing -> INVALIDDATA from the EOF check.
    let mut data = header.clone();
    data.extend_from_slice(&7_562u32.to_le_bytes());
    assert_eq!(open(&data).unwrap_err(), AVERROR_INVALIDDATA);

    // Complete table with an oversized entry still yields EINVAL before the
    // CRC is even read.
    let mut data = header;
    data.extend_from_slice(&0x4000_0000u32.to_le_bytes());
    data.extend_from_slice(&0u32.to_le_bytes());
    data.extend_from_slice(&0u32.to_le_bytes()); // stored table CRC
    assert_eq!(open(&data).unwrap_err(), -22);
}

#[test]
fn tta_header_crc_error_is_invalid() {
    // ffprobe 9.1: "Header CRC error".
    let mut data = MONO.to_vec();
    data[18] ^= 0xff;
    assert_eq!(open(&data).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_nonsense_samplerate_is_invalid() {
    // ffprobe 9.1: "nonsense samplerate".
    let mut data = MONO.to_vec();
    data[10..14].copy_from_slice(&1_000_001u32.to_le_bytes());
    fix_header_crc(&mut data);
    assert_eq!(open(&data).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_zero_samples_is_invalid() {
    // ffprobe 9.1: "invalid number of samples".
    let mut data = MONO.to_vec();
    data[14..18].copy_from_slice(&0u32.to_le_bytes());
    fix_header_crc(&mut data);
    assert_eq!(open(&data).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_invalid_totalframes_is_invalid() {
    // rate 1 -> frame_size 1; 0xFFFFFFFF samples -> totalframes -1 as int.
    // ffprobe 9.1: "totalframes -1 invalid".
    let mut data = MONO.to_vec();
    data[10..14].copy_from_slice(&1u32.to_le_bytes());
    data[14..18].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    fix_header_crc(&mut data);
    assert_eq!(open(&data).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn tta_empty_mux_matches_ffmpeg() {
    // ffmpeg -f lavfi -i anullsrc=r=44100:cl=mono -t 0 -c:a tta
    //        -fflags +bitexact empty.tta
    // is exactly 26 bytes: header, nb_samples = 0, header CRC, empty seek
    // table and its CRC (0).  The encoder reports 8-bit samples for u8
    // input and no extradata reaches the muxer.
    const EMPTY: &[u8] = &[
        0x54, 0x54, 0x41, 0x31, 0x01, 0x00, 0x01, 0x00, 0x08, 0x00, 0x44, 0xAC, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0xC7, 0x6A, 0x69, 0x0C, 0x00, 0x00, 0x00, 0x00,
    ];
    let mut mux = TtaMuxer::new();
    let mut ctx = AVFormatContext::new("empty.tta");
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_TTA);
    st.codecpar.sample_rate = 44_100;
    st.codecpar.ch_layout.nb_channels = 1;
    st.codecpar.bits_per_raw_sample = 8;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    // avpriv_set_pts_info(s->streams[0], 64, 1, 44100).
    assert_eq!(
        ctx.streams[0].time_base,
        rustmpeg_util::AVRational::new(1, 44_100)
    );
    assert_eq!(ctx.streams[0].pts_wrap_bits, 64);
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    assert_eq!(io.into_bytes(), EMPTY);
}

#[test]
fn tta_mux_keeps_timebase_for_invalid_rate() {
    // avpriv_set_pts_info(..., 1, 0) is rejected: time_base and
    // pts_wrap_bits keep their previous values (AVStream::new defaults).
    let mut mux = TtaMuxer::new();
    let mut ctx = AVFormatContext::new("zero.tta");
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_TTA);
    st.codecpar.sample_rate = 0;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].time_base,
        rustmpeg_util::AVRational::new(0, 1)
    );
    assert_eq!(ctx.streams[0].pts_wrap_bits, 33);
    // tta_write_header still emits the 14 fixed bytes.
    assert_eq!(io.into_bytes().len(), 14);
}
