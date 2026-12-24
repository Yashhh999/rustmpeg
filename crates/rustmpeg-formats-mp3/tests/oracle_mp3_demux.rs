//! Extra oracle coverage for the MP3 demuxer paths added while auditing
//! `mp3dec.c` against release/9.1: consecutive leading ID3v2 tags, the
//! case-insensitive iTunSMPB dictionary lookups, ReplayGain export ordering
//! and the probe score of real files.

use rustmpeg_format_core::InputFormat;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_formats_mp3::id3v2::{
    ID3V2_DEFAULT_MAGIC, Metadata, id3v2_match, id3v2_tag_len,
};
use rustmpeg_formats_mp3::id3v2enc::id3v2_write_simple;
use rustmpeg_formats_mp3::{Mp3Demuxer, probe_bytes};

fn read(dir: &str, name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn demux(data: &[u8]) -> AVFormatContext {
    let mut io = MemoryIo::from_slice(data);
    let mut ctx = AVFormatContext::new("in.mp3");
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    ctx
}

fn metadata_pairs(ctx: &AVFormatContext) -> Vec<(String, String)> {
    ctx.metadata
        .as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

/// `c_multi_tag.mp3` holds three consecutive ID3v2 tags (v2.3 + v2.4 + v2.2).
/// `avformat_open_input` consumes all of them before `mp3_read_header`; the
/// demuxer must expose the merged dictionary (reference ffprobe 9.1:
/// `title=First`, `artist=Second`, `album=Third`).
#[test]
fn consecutive_id3v2_tags_are_all_read() {
    let data = read("id3v2", "c_multi_tag.mp3");
    let mut off = 0usize;
    while off + 10 <= data.len() && id3v2_match(&data[off..], ID3V2_DEFAULT_MAGIC) {
        off += id3v2_tag_len(&data[off..]) as usize;
    }
    assert_eq!(off, 78, "three leading tags, 78 bytes total");
    let ctx = demux(&data);
    assert_eq!(
        metadata_pairs(&ctx),
        [
            ("title".to_string(), "First".to_string()),
            ("artist".to_string(), "Second".to_string()),
            ("album".to_string(), "Third".to_string()),
        ]
    );
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 44100);
}

/// `av_dict_get` is case-insensitive: an uppercase `ITUNSMPB` TXXX key must be
/// found by `find_itunes_smpb` just like the canonical spelling.
#[test]
fn itunes_smpb_key_is_case_insensitive() {
    let audio = read("mp3enc_mux", "a_cbr_in.mp3");
    let mut md: Metadata = vec![(
        "ITUNSMPB".to_string(),
        " 00000000 00000840 000001C0 000000000001F40".to_string(),
    )];
    let tag = id3v2_write_simple(&mut md, 4, ID3V2_DEFAULT_MAGIC, 0).unwrap();
    let mut data = tag;
    data.extend_from_slice(&audio);

    let ctx = demux(&data);
    let st = &ctx.streams[0];
    // priming 0x840, remainder 0x1C0, samples 0x1F40 (44100 Hz -> 320 ticks).
    assert_eq!(st.codecpar.initial_padding, 0x840);
    assert_eq!(st.codecpar.trailing_padding, 0x1C0);
    assert_eq!(st.start_time, 0x840 * 320);
    assert_eq!(st.duration, 0x1F40 * 320);
}

/// ReplayGain export order: `mp3_parse_info_tag` attaches the CRC-validated
/// Xing/LAME ReplayGain first, then `mp3_read_header` calls
/// `ff_replaygain_export(st, s->metadata)` for `REPLAYGAIN_*` tags.
#[test]
fn replaygain_export_order_xing_then_metadata() {
    use rustmpeg_format_core::replaygain::AVReplayGain;

    let audio = read("mp3enc_mux", "k_rg_in.mp3");
    let mut md: Metadata = vec![
        ("REPLAYGAIN_TRACK_GAIN".to_string(), "-1.5 dB".to_string()),
        ("REPLAYGAIN_TRACK_PEAK".to_string(), "0.5".to_string()),
    ];
    let tag = id3v2_write_simple(&mut md, 4, ID3V2_DEFAULT_MAGIC, 0).unwrap();
    let mut data = tag;
    data.extend_from_slice(&audio);

    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("in.mp3");
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    let xing = AVReplayGain {
        track_gain: -350_000,
        track_peak: 12_500,
        album_gain: 200_000,
        album_peak: 0,
    };
    let meta = AVReplayGain {
        track_gain: -150_000,
        track_peak: 50_000,
        album_gain: i32::MIN,
        album_peak: 0,
    };
    assert_eq!(d.replaygain_entries(), &[xing, meta]);
    assert_eq!(d.replaygain(), Some(xing));
}

/// `mp3_read_probe` scores for real files, matching the `probe_score` field
/// ffprobe 9.1 reports for them (all five-frame files land in the
/// `AVPROBE_SCORE_EXTENSION / 2` tier).
#[test]
fn probe_scores_match_ffprobe() {
    for name in [
        "a_cbr_in.mp3",
        "c_vbr_in.mp3",
        "e_mono_in.mp3",
        "b_cbr_v4_out.mp3",
        "d_vbr_v4_out.mp3",
        "f_mono_v3_out.mp3",
    ] {
        assert_eq!(probe_bytes(&read("mp3enc_mux", name)), 25, "{name}");
    }
}
