//! Unit-level tests for the APE demuxer: probe, header fields, legacy
//! layouts, error paths, seek table seek, leading junk and APE tags.

mod common;

use common::{build_v3990, demux_all, demux_at, fixture};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_ape::ApeDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational};

fn patch_u16(data: &mut [u8], off: usize, v: u16) {
    data[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn patch_u32(data: &mut [u8], off: usize, v: u32) {
    data[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_header_only(data: &[u8]) -> Result<(ApeDemuxer, AVFormatContext), i32> {
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io)?;
    Ok((demux, ctx))
}

fn tag_footer(version: u32, tag_bytes: u32, fields: u32, flags: u32) -> Vec<u8> {
    let mut t = b"APETAGEX".to_vec();
    t.extend_from_slice(&version.to_le_bytes());
    t.extend_from_slice(&tag_bytes.to_le_bytes());
    t.extend_from_slice(&fields.to_le_bytes());
    t.extend_from_slice(&flags.to_le_bytes());
    t.extend_from_slice(&[0u8; 8]);
    t
}

#[test]
fn probe_scores_match_upstream() {
    let data = fixture("new20.ape");
    assert_eq!(ApeDemuxer::probe_bytes(&data), 100);
    let mut bad = data.clone();
    patch_u16(&mut bad, 4, 3700);
    assert_eq!(ApeDemuxer::probe_bytes(&bad), 25);
    // The C probe reads AV_RL16(p->buf+4) from the zero-padded probe buffer:
    // a buffer ending after "MAC " sees version 0 -> score 25.
    assert_eq!(ApeDemuxer::probe_bytes(b"MAC \x96"), 25);
    assert_eq!(ApeDemuxer::probe_bytes(b"MAC "), 25);
    assert_eq!(ApeDemuxer::probe_bytes(b"MAC"), 0);
    assert_eq!(ApeDemuxer::probe_bytes(b"RIFFxxxx"), 0);
    assert_eq!(ApeDemuxer::probe_bytes(b""), 0);
}

#[test]
fn zero_sample_rate_keeps_default_time_base() {
    // avpriv_set_pts_info(st, 64, 1, 0) is rejected ("Ignoring attempt to
    // set invalid timebase 1/0 for st:0" in ffprobe 9.1), so the stream keeps
    // avformat_new_stream's default 1/90000 (33 wrap bits). ffprobe 9.1 then
    // reports bitrate 7783 kb/s for this 216-byte file, i.e. duration 222us.
    let mut data = fixture("new20.ape");
    patch_u32(&mut data, 72, 0); // samplerate
    let (demux, ctx) = read_header_only(&data).unwrap();
    assert_eq!(demux.header().samplerate, 0);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 90000));
    assert_eq!(ctx.streams[0].pts_wrap_bits, 33);
    assert_eq!(ctx.streams[0].duration, 20);
    assert_eq!(ctx.duration, 222); // av_rescale_q(20, 1/90000, 1/1000000)
}

#[test]
fn modern_header_fields() {
    let data = fixture("new20.ape");
    let d = demux_all(&data);
    let h = d.demux.header();
    assert_eq!(h.fileversion, 3990);
    assert_eq!(h.descriptorlength, 52);
    assert_eq!(h.headerlength, 52);
    assert_eq!(h.seektablelength, 4);
    assert_eq!(h.wavheaderlength, 0);
    assert_eq!(h.compressiontype, 2000);
    assert_eq!(h.formatflags, 0);
    assert_eq!(h.blocksperframe, 294_912);
    assert_eq!(h.finalframeblocks, 20);
    assert_eq!(h.totalframes, 1);
    assert_eq!(h.bps, 16);
    assert_eq!(h.channels, 1);
    assert_eq!(h.samplerate, 44_100);
    assert_eq!(h.junklength, 0);
    assert_eq!(h.firstframe, 108);
    assert_eq!(h.totalsamples, 20);
}

#[test]
fn legacy_header_fields() {
    let d = demux_all(&fixture("v3800_8bit.ape"));
    let h = d.demux.header();
    assert_eq!(h.fileversion, 3800);
    assert_eq!(h.descriptorlength, 0);
    assert_eq!(h.headerlength, 32);
    assert_eq!(h.bps, 8);
    assert_eq!(h.blocksperframe, 9216);
    assert_eq!(d.ctx.streams[0].codecpar.bits_per_coded_sample, 8);

    let d = demux_all(&fixture("v3900_24bit.ape"));
    let h = d.demux.header();
    assert_eq!(h.fileversion, 3900);
    assert_eq!(h.bps, 24);
    assert_eq!(h.blocksperframe, 73_728);

    let d = demux_all(&fixture("v3950_3f.ape"));
    assert_eq!(d.demux.header().blocksperframe, 294_912);

    let d = demux_all(&fixture("v3900_peak_seek.ape"));
    assert_eq!(d.demux.header().headerlength, 40);
}

#[test]
fn packet_prefix_and_payload() {
    let data = fixture("new20.ape");
    let d = demux_all(&data);
    assert_eq!(d.packets.len(), 1);
    let p = &d.packets[0];
    assert_eq!(p.size(), 116);
    assert_eq!(&p.data()[0..4], &20u32.to_le_bytes());
    assert_eq!(&p.data()[4..8], &0u32.to_le_bytes());
    assert_eq!(&p.data()[8..], &data[108..]);
    assert_eq!(p.pts, 0);
    assert_eq!(p.dts, 0);
    assert_eq!(p.duration, 20);
    assert_eq!(p.stream_index, 0);
    assert!(p.is_key());
}

#[test]
fn invalid_magic_and_version() {
    let mut data = fixture("new20.ape");
    data[0] = b'X';
    assert_eq!(read_header_only(&data).err(), Some(AVERROR_INVALIDDATA));

    let mut data = fixture("new20.ape");
    patch_u16(&mut data, 4, 3700);
    assert_eq!(read_header_only(&data).err(), Some(AVERROR_PATCHWELCOME));
}

#[test]
fn no_frames_is_einval() {
    let data = build_v3990(&[], 0, 0, &[], &[], &[]);
    assert_eq!(read_header_only(&data).err(), Some(-22));
}

#[test]
fn seektable_shorter_than_frames() {
    let mut data = fixture("new20.ape");
    patch_u32(&mut data, 0x10, 0); // seektablelength
    assert_eq!(read_header_only(&data).err(), Some(AVERROR_INVALIDDATA));
}

#[test]
fn seektable_truncated() {
    let data = fixture("multi4.ape");
    // Keep the descriptor + header block + the first seek entry only.
    let truncated = &data[..52 + 24 + 4];
    assert_eq!(read_header_only(truncated).err(), Some(AVERROR_INVALIDDATA));
}

#[test]
fn too_many_frames_rejected() {
    let mut data = fixture("new20.ape");
    patch_u32(&mut data, 0x40, u32::MAX / 32 + 1); // totalframes
    assert_eq!(read_header_only(&data).err(), Some(AVERROR_INVALIDDATA));
}

#[test]
fn read_packet_before_header_fails() {
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    let mut io = MemoryIo::from_slice(&fixture("new20.ape"));
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).err(),
        Some(AVERROR_INVALIDDATA)
    );
}

#[test]
fn seek_by_timestamp_and_flag_semantics() {
    let data = fixture("multi4.ape");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    demux.read_header(&mut ctx, &mut io).unwrap();

    demux.read_seek(&mut ctx, &mut io, 40, false).unwrap();
    assert_eq!(demux.current_frame(), 2);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 40);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 60);

    // First entry with pts >= target (upstream uses b when BACKWARD unset).
    demux.read_seek(&mut ctx, &mut io, 41, false).unwrap();
    assert_eq!(demux.current_frame(), 3);
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 60);

    // ape_read_seek ignores AVSEEK_FLAG_BYTE: ts is always a timestamp.
    demux.read_seek(&mut ctx, &mut io, 41, true).unwrap();
    assert_eq!(demux.current_frame(), 3);

    // The full flags entry point honours AVSEEK_FLAG_BACKWARD exactly like
    // av_index_search_timestamp: last entry with pts <= target.
    use rustmpeg_format_core::avio::{AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD};
    demux
        .read_seek_flags(&mut io, 41, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(demux.current_frame(), 2);
    demux
        .read_seek_flags(&mut io, 40, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(demux.current_frame(), 2);
    // ANY does not change the keyframe-only index search.
    demux
        .read_seek_flags(&mut io, 41, AVSEEK_FLAG_BACKWARD | AVSEEK_FLAG_ANY)
        .unwrap();
    assert_eq!(demux.current_frame(), 2);
    // BACKWARD below the first timestamp returns -1 (m == a == -1).
    assert_eq!(
        demux.read_seek_flags(&mut io, -5, AVSEEK_FLAG_BACKWARD),
        Err(-1)
    );

    demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    assert_eq!(demux.current_frame(), 0);

    assert_eq!(demux.read_seek(&mut ctx, &mut io, 1000, false), Err(-1));
}

#[test]
fn leading_junk_is_junklength() {
    let base = fixture("new20.ape");
    let mut data = b"ID3\x04\x00\x00\x00\x00\x00\x1e".to_vec(); // id3v2 header
    data.extend_from_slice(&[0u8; 30]);
    let prefix = data.len() as i64;
    data.extend_from_slice(&base);

    let d = demux_at(&data, prefix);
    assert_eq!(d.demux.header().junklength, prefix as u32);
    assert_eq!(d.demux.frames()[0].pos, 108 + prefix);
    assert_eq!(d.packets.len(), 1);
    assert_eq!(&d.packets[0].data()[8..], &base[108..]);
}

#[test]
fn ape_tag_text_fields_and_start() {
    let d = demux_all(&fixture("tag_end.ape"));
    assert_eq!(d.demux.apetag_start(), 216);
    let mut tags = d.demux.tags().to_vec();
    tags.sort();
    assert_eq!(
        tags,
        vec![
            ("Artist".to_string(), "Someone".to_string()),
            ("Title".to_string(), "Test".to_string())
        ]
    );
    // Upstream includes the tag bytes in the final packet size.
    assert_eq!(d.packets[0].size(), 188);

    let d = demux_all(&fixture("tag_hdr.ape"));
    assert_eq!(d.demux.apetag_start(), 216);
    assert_eq!(d.demux.tags(), &[("Title".to_string(), "Test".to_string())]);
    assert_eq!(d.packets[0].size(), 196);
}

#[test]
fn ape_tag_rejects_invalid_footers() {
    let base = fixture("new20.ape");
    let frame = &base[108..];
    let cases = [
        tag_footer(3000, 32, 0, 0),          // unsupported version
        tag_footer(2000, u32::MAX, 0, 0),    // absurd tag size
        tag_footer(2000, 32, 0, 1 << 29),    // footer claims to be a header
        tag_footer(2000, 32, 70_000, 0),     // too many fields
    ];
    for tag in cases {
        let data = build_v3990(&[frame.to_vec()], 20, 20, &[], &[], &tag);
        let d = demux_all(&data);
        assert_eq!(d.demux.apetag_start(), 0);
        assert!(d.demux.tags().is_empty());
        // The tag bytes still belong to the last packet (computed earlier).
        assert_eq!(d.packets[0].size(), 108 + tag.len() + 8);
    }
}

#[test]
fn empty_tag_footer_is_accepted() {
    let base = fixture("new20.ape");
    let frame = &base[108..];
    let tag = tag_footer(2000, 32, 0, 0);
    let data = build_v3990(&[frame.to_vec()], 20, 20, &[], &[], &tag);
    let d = demux_all(&data);
    assert_eq!(d.demux.apetag_start(), 216);
    assert!(d.demux.tags().is_empty());
}

#[test]
fn demuxer_is_reusable() {
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("a.ape");
    let mut io = MemoryIo::from_slice(&fixture("new20.ape"));
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(demux.header().totalframes, 1);

    let mut ctx2 = AVFormatContext::new("b.ape");
    let mut io2 = MemoryIo::from_slice(&fixture("multi4.ape"));
    demux.read_header(&mut ctx2, &mut io2).unwrap();
    assert_eq!(demux.header().totalframes, 4);
    assert_eq!(demux.frames().len(), 4);
    assert_eq!(demux.current_frame(), 0);
}

#[test]
fn eof_after_all_packets() {
    let data = fixture("multi4.ape");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    demux.read_header(&mut ctx, &mut io).unwrap();
    for _ in 0..4 {
        demux.read_packet(&mut ctx, &mut io).unwrap();
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).err(),
        Some(AVERROR_EOF)
    );
}

#[test]
fn packet_entirely_past_eof_is_eof() {
    // Inflating wavheaderlength puts the first frame past the end of the
    // file, so the final packet size falls back to finalframeblocks * 8 and
    // avio_read() consumes nothing at EOF: ape_read_packet returns
    // AVERROR_EOF instead of an empty packet (ffprobe 9.1 reads no packet).
    let mut data = fixture("new20.ape");
    patch_u32(&mut data, 20, 1000); // wavheaderlength
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(demux.frames()[0].pos, 1108);
    assert_eq!(demux.frames()[0].size, 160); // 20 final blocks * 8
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).err(),
        Some(AVERROR_EOF)
    );
}

#[test]
fn input_format_descriptor_and_extensions_match_ape_c() {
    use rustmpeg_format_core::format::{av_match_ext, ProbeData};
    use rustmpeg_formats_ape::{ape_probe, APE_EXTENSIONS};

    assert_eq!(ApeDemuxer::EXTENSIONS, "ape,apl,mac");
    assert_eq!(APE_EXTENSIONS, "ape,apl,mac");
    let d = ApeDemuxer::input_format_desc();
    assert_eq!(d.name, "ape");
    assert_eq!(d.extensions, Some("ape,apl,mac"));
    assert_eq!(d.mime_type, None);
    assert_eq!(d.flags, 0);
    let probe = d.read_probe.expect("read_probe callback");

    let data = fixture("new20.ape");
    let pd = ProbeData {
        filename: "new20.ape",
        buf: &data,
        mime_type: None,
    };
    assert_eq!(probe(&pd), 100);
    assert_eq!(ape_probe(&pd), 100);
    let short = ProbeData {
        filename: "short.ape",
        buf: b"MAC ",
        mime_type: None,
    };
    assert_eq!(probe(&short), 25);

    for name in ["song.ape", "song.apl", "song.mac", "SONG.APE", "a.b.mac"] {
        assert_eq!(av_match_ext(Some(name), APE_EXTENSIONS), 1, "{name}");
    }
    for name in ["song.mp3", "song.ap", "song", "ape"] {
        assert_eq!(av_match_ext(Some(name), APE_EXTENSIONS), 0, "{name}");
    }
}

#[test]
fn trailing_id3v1_is_not_parsed_by_ape_demuxer() {
    // ape.c/apetag.c never call ff_id3v1_read; ffprobe 9.1 shows no tags for
    // an APE file with an appended ID3v1 tag. The 128 bytes are ordinary
    // trailing data, so they are included (word-aligned) in the final packet.
    let mut data = fixture("new20.ape");
    let mut id3v1 = [0u8; 128];
    id3v1[0..3].copy_from_slice(b"TAG");
    id3v1[3..19].copy_from_slice(b"Title From ID3v1");
    id3v1[33..39].copy_from_slice(b"Artist");
    data.extend_from_slice(&id3v1);
    assert_eq!(data.len(), 344);

    let d = demux_all(&data);
    assert_eq!(d.ctx.streams.len(), 1, "no tag-created streams");
    assert!(d.demux.tags().is_empty(), "no ID3v1 metadata");
    assert_eq!(d.demux.apetag_start(), 0);
    assert_eq!(d.packets.len(), 1);
    // final_size = 344 - 108 = 236 (already 4-aligned), packet = 236 + 8.
    assert_eq!(d.packets[0].size(), 244);
    assert_eq!(&d.packets[0].data()[8..], &data[108..]);
}

#[test]
fn extensions_match_ffmpeg_9_1() {
    let ffmpeg = std::env::var_os("FFMPEG").or_else(|| {
        let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join(exe))
            .find(|c| !c.components().any(|x| x.as_os_str() == "target") && c.is_file())
            .map(|c| c.into_os_string())
    });
    let Some(ffmpeg) = ffmpeg else {
        eprintln!("system ffmpeg not found; skipping demuxer descriptor oracle");
        return;
    };
    let out = std::process::Command::new(ffmpeg)
        .args(["-hide_banner", "-h", "demuxer=ape"])
        .output()
        .expect("run ffmpeg -h demuxer=ape");
    assert!(
        out.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.starts_with("Demuxer ape [Monkey's Audio]:"),
        "unexpected ffmpeg output: {text}"
    );
    let line = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("Common extensions: "))
        .expect("Common extensions line");
    let ext = line.trim().strip_suffix('.').expect("trailing dot");
    assert_eq!(ext, ApeDemuxer::EXTENSIONS);
}
