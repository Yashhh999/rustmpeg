//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for the
//! WAV metadata features: `LIST`/`INFO` (`ff_read_riff_info` +
//! `ff_riff_write_info`), `bext` broadcast extension (`wav_parse_bext_tag` +
//! `bwf_write_bext_chunk`) and `cue `/`adtl` chapters (`wav_read_header`).
//!
//! Fixture bytes live under `tests/list_info/` and were produced at dev time
//! from a deterministic 64-sample S16LE mono 8 kHz payload (`payload.raw`,
//! sample i = (i*37 - 1000) mod 30000) with:
//!
//! ```text
//! ffmpeg -f s16le -ar 8000 -ac 1 -i payload.raw -c:a pcm_s16le -fflags +bitexact \
//!   -metadata title=Hello -metadata artist=World -metadata comment="A comment" \
//!   -metadata copyright="(c) 2026" -metadata date=2024-12-19 -metadata genre=Rock \
//!   -metadata language=eng -metadata album="An Album" -metadata track=3 \
//!   -metadata timecode=01:02:03:04 -metadata encoded_by=Me meta_generic.wav
//! ffmpeg ... -metadata title="Café ☃" -metadata comment=odd meta_utf8.wav
//! ffmpeg ... -rf64 always -metadata title=Hello -metadata artist=World meta_rf64.wav
//! ffmpeg ... -metadata ISBJ=Subject -metadata inam=lower -metadata IKEY=kw meta_native.wav
//! ffmpeg ... -fflags +bitexact -write_bext 1 -metadata description="A description" \
//!   -metadata originator=Orig -metadata originator_reference=OrigRef \
//!   -metadata origination_date=2024-12-19 -metadata origination_time=01:02:03 \
//!   -metadata time_reference=123456 -metadata umid=0x0123... (64 hex) \
//!   -metadata coding_history="A=PCM,F=8000,W=16,M=mono" bext/bext.wav
//! ```
//!
//! `chapters/chapters.wav` was assembled by hand (fmt, `cue ` with ids 1/3/7 at
//! sample offsets 800/1600/3200, `LIST`/`adtl` `labl` titles Intro/Middle/End,
//! data); ffprobe 9.1 reports the three chapters with `time_base 1/8000`.
//!
//! `meta_trailing.wav` is `meta_generic.wav` with the `LIST` chunk moved after
//! `data` (same RIFF size); ffprobe 9.1 reports the identical tags for it,
//! which exercises the post-`data` header scan.
//!
//! `rf64/rf64_always.wav` is the same 64-sample payload written with
//! `-rf64 always -fflags +bitexact`: RF64 header, 28-byte `ds64`
//! (riff size 200, data size 128, sample count 64), `data` size
//! `0xFFFFFFFF`. It is both a demux fixture and the byte-exact oracle for
//! [`WavMuxer::patch_trailer`] (upstream `wav_write_trailer`).
//!
//! `xma2/xma2.wav` was assembled by hand (XMA2 chunk before `fmt `, version 3,
//! one stream, 48 kHz, 960 samples, 2 channels, 36-byte extradata, 8 bytes of
//! `data`); ffprobe 9.1 reports codec `xma2`, `time_base 1/48000`,
//! `duration_ts 960`, `channels 2`, `extradata_size 36` and a single 8-byte
//! packet at pos 88.
//!
//! `smv/smv.wav` was assembled by hand (PCM s16 mono 8 kHz `fmt `, 16-byte
//! `data`, then `SMV0` with the ASCII "0200" size, version 0, 320x240,
//! block size 32, 25 fps, 100 frames, 2 frames/JPEG, two 32-byte video
//! blocks); ffprobe 9.1 reports a second `smvjpeg` stream, 320x240,
//! `time_base 1/25`, `duration_ts 100`, `extradata_size 4`.
//!
//! `sample_count/*.wav` were produced by ffmpeg 9.1 from a 0.05 s 8 kHz sine:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.05 \
//!   -c:a adpcm_ms -ac 2 -fflags +bitexact adpcm_ms_stereo.wav
//! ffmpeg ... -c:a adpcm_ima_wav -ac 1 -fflags +bitexact adpcm_ima_mono.wav
//! ffmpeg ... -c:a pcm_u8 -ac 3 -fflags +bitexact pcm_u8_3ch.wav
//! ```
//!
//! Their ffprobe `duration_ts` (1024 / 2048 / 400) is wavdec.c's
//! `sample_count` (`fact` counts are rejected by the wrong-count check and
//! recomputed from the data size).
//!
//! `spdif/spdif.wav` wraps an IEC 61937 stream in a PCM-tagged WAV:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.1" \
//!   -c:a ac3 -b:a 192k -fflags +bitexact -f spdif spdif_short.bin
//! :: RIFF/WAVE, fmt PCM tag 1 stereo 48 kHz s16, data = spdif_short.bin
//! ffmpeg -i spdif/spdif.wav -c:a copy -f ac3 spdif/ac3.ac3
//! ```
//!
//! ffprobe 9.1 (with `-fflags noparse` for the raw demuxer packets) reports
//! `codec_name=ac3`, `codec_tag=0x0001`, `sample_rate=48000`,
//! `time_base=1/48000`, `duration_ts=6144`, `format_name=wav`,
//! `duration=0.128000`, and four packets `(size=768,
//! pts=dts=0/1536/3072/4608, duration=1536, pos=44/6188/12332/18476)`.
//! (ffprobe shows `channels=1` because its stream-info decoder probe replaces
//! the WAV `fmt ` channel count with the mono AC3 layout; wavdec's codecpar
//! keeps the `fmt ` values, 2 channels.) `spdif/ac3.ac3` is the ffmpeg 9.1
//! extraction of the exact packet payloads (3072 bytes, MD5
//! `079C68B13CFD597A3A162CBA8A17D9D4`, `ff_spdif_bswap_buf16` output).
//!
//! `id3/id3_meta.wav` and `id3/id3_meta_after.wav` are the same WAV with an
//! ID3v2.4 chunk (`TIT2`, `TPE1`, `TALB`, `TDRC`, `COMM` eng, `PRIV` owner
//! `owner` with data `41 00 5c ff`, an `APIC` PNG picture and a `CHAP` frame
//! 0..500 ms whose nested `TIT2` is "Chapter One") placed before or after
//! `data`. `id3/id3_v23.wav` and `id3/id3_lower.wav` carry a v2.3 tag in an
//! `ID3 `/`id3 ` chunk after `data` with `TIT2`, `TYER` 2024, `TDAT` 1912 and
//! `TIME` 0102. ffprobe 9.1 reports:
//!
//! * `id3_meta*.wav` format tags `title=Hello ID3`, `artist=The Artist`,
//!   `album=Test Album`, `date=2024-12-19`, `comment-eng=A comment`,
//!   `id3v2_priv.owner=A\x00\x5c\xff`; stream 1 `png` with
//!   `attached_pic=1`, tags `title=cover`, `comment=Cover (front)`; chapter
//!   `start=0`, `end=500`, `time_base=1/1000`, `title=Chapter One`; audio
//!   packet `size=128 pos=294` (before) or `pos=44` (after).
//! * `id3_v23.wav` / `id3_lower.wav` tags `title=Hello v23`,
//!   `date=2024-12-19 01:02`; audio packet `size=128 pos=44`.
//!
//! Expected metadata below is ffprobe 9.1's `format_tags` output; packet
//! tuples `(size, pts, dts, duration, pos)` are ffprobe's packet fields.
//! Stream durations are wavdec.c's `sample_count` (`ffprobe duration_ts`);
//! `meta_generic.wav` is also the byte-exact mux oracle: our muxer + the
//! seekable size patch must reproduce the file ffmpeg wrote.
//!
//! # RF64_AUTO / peak / HEAAC / strict-compliance oracle fixtures
//!
//! All of these were written by the system ffmpeg 9.1 with the same 0.05 s
//! (or 0.3 s) 440 Hz 8 kHz sine and `-fflags +bitexact` so the peak chunk's
//! ASCII timestamp is zeroed:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.3 \
//!   -af "asetpts=if(gt(N,0),PTS+4294967296,PTS)" -c:a pcm_alaw -ac 1 \
//!   -fflags +bitexact -rf64 auto rf64/rf64_auto_fact.wav
//! ffmpeg ... -c:a pcm_s16le -ac 1 -fflags +bitexact -write_peak on \
//!   -rf64 auto rf64/rf64_auto_peak.wav
//! ffmpeg ... -c:a pcm_s16le -ac 1 -fflags +bitexact -write_peak on \
//!   -rf64 always rf64/rf64_always_peak.wav
//! ffmpeg ... -c:a pcm_u8 -ac 1 -fflags +bitexact -write_peak on \
//!   -peak_format 1 -peak_ppv 2 -rf64 auto rf64/rf64_auto_8bitpeak.wav
//! ffmpeg ... -c:a pcm_s16le -ac 1 -fflags +bitexact -write_peak only \
//!   -rf64 auto rf64/rf64_auto_peakonly.wav
//! ffmpeg ... -c:a aac -ac 2 -fflags +bitexact -tag:a 0x1610 \
//!   heaac/heaac_1610.wav
//! ffmpeg ... -c:a pcm_s16le -channel_layout downmix -strict 0 \
//!   -fflags +bitexact strict/layout_downmix_normal.wav
//! ffmpeg ... -c:a pcm_s16le -channel_layout downmix -strict -2 \
//!   -fflags +bitexact strict/layout_downmix_unofficial.wav
//! ffmpeg ... -c:a pcm_s16le -ac 2 -fflags +bitexact -write_peak on \
//!   peak/peak_stereo.wav
//! ffmpeg ... -c:a pcm_u8 -ac 1 -fflags +bitexact -write_peak on \
//!   -peak_format 1 -peak_ppv 1 peak/peak_u8.wav
//! ffmpeg ... -c:a pcm_s16le -ac 1 -fflags +bitexact -write_peak on \
//!   -peak_format 1 -peak_ppv 2 peak/peak_s16_fmt1_ppv2.wav
//! ffmpeg ... -c:a pcm_s16le -ac 1 -fflags +bitexact -write_peak on \
//!   -peak_ppv 1 -peak_block_size 100 peak/peak_ppv1.wav
//! ```
//!
//! ffprobe 9.1 values and what each file exercises:
//!
//! * `rf64/rf64_auto_fact.wav` (`pcm_alaw`, 8000 Hz, 1 ch, `duration_ts`
//!   2400, size 2494): `RF64_AUTO` with a `fact` count above `UINT32_MAX`.
//!   The tiny file is still written as RF64 because ds64 sample count is
//!   `4294969696` (0x100000960) > `UINT32_MAX`; `fact` and the on-disk `data`
//!   size are `0xFFFFFFFF`, ds64 data size is 2400. This is the
//!   `wav_write_trailer` fact-overflow branch that rewrites `fmt`+`JUNK`
//!   into `ds64`+`fmt`.
//! * `rf64/rf64_auto_peak.wav` (s16le, 8000 Hz, 1 ch, `duration_ts` 400,
//!   size 1016): `-rf64 auto -write_peak on` stays plain RIFF with the
//!   36-byte `JUNK` reservation after `fmt ` and the `levl` chunk after
//!   `data`.
//! * `rf64/rf64_always_peak.wav` (same stream, size 1016): `-rf64 always
//!   -write_peak on`, ds64 riff/data/sample sizes 1008/800/400, `levl`
//!   chunk after `data`, data size field `0xFFFFFFFF`.
//! * `rf64/rf64_auto_8bitpeak.wav` (`pcm_u8`, 8000 Hz, 1 ch,
//!   `duration_ts` 400, size 612): `RF64_AUTO` + 8-bit peak (`peak_format 1`,
//!   `peak_ppv 2`), stays RIFF with `JUNK`.
//! * `rf64/rf64_auto_peakonly.wav` (size 148): `-rf64 auto -write_peak only`;
//!   `wav_init` downgrades `RF64_AUTO` to `NEVER`, so there is no fmt/data
//!   and the file is `RIFF`/`WAVE` + `levl` only.
//! * `heaac/heaac_1610.wav` (codec aac, tag 0x1610, 48000 Hz, 2 ch,
//!   `duration_ts` 3424, size 454): HEAACWAVEFORMAT mux oracle (`cbSize` =
//!   extradata + 12, `wPayloadType` 0 for raw).
//! * `strict/layout_downmix_normal.wav` and
//!   `strict/layout_downmix_unofficial.wav` (pcm_s16le, 8000 Hz, 2 ch,
//!   `duration_ts` 400, size 1668): `-strict 0` writes `dwChannelMask = 0`
//!   for the 0x60000000 "downmix" layout; `-strict -2` writes
//!   0x60000000. ffprobe reports `channel_layout=downmix` only for the
//!   latter. ffmpeg's `ff_put_wav_header` writes a mask >= 0x40000 only when
//!   `strict_std_compliance < FF_COMPLIANCE_NORMAL` (or with
//!   `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK` unset).
//! * `peak/peak_stereo.wav`, `peak/peak_u8.wav`,
//!   `peak/peak_s16_fmt1_ppv2.wav`, `peak/peak_ppv1.wav`: peak envelope
//!   variants (stereo accumulation, 8-bit PCM peak, uint8/ppv2 on 16-bit
//!   audio with `/256`, uint16/ppv1 with block size 100).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_wav::mux::{
    patch_sizes, FF_COMPLIANCE_EXPERIMENTAL, FF_COMPLIANCE_NORMAL, FF_COMPLIANCE_STRICT,
    FF_COMPLIANCE_UNOFFICIAL, PEAK_FORMAT_UINT16, PEAK_FORMAT_UINT8, PEAK_ON, PEAK_ONLY,
    RF64_ALWAYS, RF64_AUTO,
};
use rustmpeg_formats_wav::{WavDemuxer, WavMuxer};
use rustmpeg_util::opt::{av_dict_set, AVDictionary};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AV_NOPTS_VALUE, AV_SAMPLE_FMT_S16};

/// (size, pts, dts, duration, pos)
type Pkt = (usize, i64, i64, i64, i64);

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    /// Generic metadata after `ff_metadata_conv(..., ff_riff_info_conv)`.
    tags: &'static [(&'static str, &'static str)],
    /// `st->duration` from wavdec.c's sample_count (ffprobe `duration_ts`).
    duration: i64,
    packets: &'static [Pkt],
}

const GENERIC_TAGS: &[(&str, &str)] = &[
    ("artist", "World"),
    ("comment", "A comment"),
    ("copyright", "(c) 2026"),
    ("date", "2024-12-19"),
    ("genre", "Rock"),
    ("language", "eng"),
    ("title", "Hello"),
    ("album", "An Album"),
    ("track", "3"),
    ("timecode", "01:02:03:04"),
    ("encoded_by", "Me"),
];

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "meta_generic.wav",
        bytes: include_bytes!("list_info/meta_generic.wav"),
        tags: GENERIC_TAGS,
        duration: 64,
        packets: &[(128, 0, 0, 64, 226)],
    },
    Fixture {
        name: "meta_trailing.wav",
        bytes: include_bytes!("list_info/meta_trailing.wav"),
        tags: GENERIC_TAGS,
        duration: 64,
        packets: &[(128, 0, 0, 64, 44)],
    },
    Fixture {
        name: "meta_utf8.wav",
        bytes: include_bytes!("list_info/meta_utf8.wav"),
        tags: &[("comment", "odd"), ("title", "Café ☃")],
        duration: 64,
        packets: &[(128, 0, 0, 64, 86)],
    },
    Fixture {
        name: "meta_native.wav",
        bytes: include_bytes!("list_info/meta_native.wav"),
        // IKEY/ISBJ have no generic mapping and keep their native names;
        // the lowercase "inam" entry is never written (AV_DICT_MATCH_CASE).
        tags: &[("IKEY", "kw"), ("ISBJ", "Subject")],
        duration: 64,
        packets: &[(128, 0, 0, 64, 84)],
    },
    Fixture {
        name: "meta_rf64.wav",
        bytes: include_bytes!("list_info/meta_rf64.wav"),
        tags: &[("artist", "World"), ("title", "Hello")],
        // ds64 data size = 128, on-disk data size is 0xFFFFFFFF.
        duration: 64,
        packets: &[(128, 0, 0, 64, 120)],
    },
    Fixture {
        name: "rf64_always.wav",
        bytes: include_bytes!("rf64/rf64_always.wav"),
        tags: &[],
        // ds64 data size = 128, on-disk data size is 0xFFFFFFFF.
        duration: 64,
        packets: &[(128, 0, 0, 64, 80)],
    },
    Fixture {
        name: "bext.wav",
        bytes: include_bytes!("bext/bext.wav"),
        // bext names after wav_metadata_conv (description -> comment,
        // originator -> encoded_by, origination_date -> date,
        // origination_time -> creation_time); the rest has no generic name.
        tags: &[
            ("comment", "A description"),
            ("encoded_by", "Orig"),
            ("originator_reference", "OrigRef"),
            ("date", "2024-12-19"),
            ("creation_time", "01:02:03"),
            ("time_reference", "123456"),
            ("umid", "0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"),
            ("coding_history", "A=PCM,F=8000,W=16,M=mono"),
        ],
        duration: 64,
        packets: &[(128, 0, 0, 64, 680)],
    },
];

fn tag_pairs(m: &Option<AVDictionary>) -> Vec<(String, String)> {
    m.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

fn demux(bytes: &[u8]) -> (AVFormatContext, WavDemuxer, MemoryIo) {
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new("fixture.wav");
    let mut io = MemoryIo::from_slice(bytes);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    (ctx, demux, io)
}

fn read_packets(demux: &mut WavDemuxer, ctx: &mut AVFormatContext, io: &mut MemoryIo) -> Vec<Pkt> {
    let mut out = Vec::new();
    loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => out.push((p.size(), p.pts, p.dts, p.duration, p.pos)),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected read error");
                break;
            }
        }
    }
    out
}

#[test]
fn demux_list_info_matches_ffprobe() {
    for f in FIXTURES {
        let (mut ctx, mut demux, mut io) = demux(f.bytes);
        let expected: Vec<(String, String)> = f
            .tags
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        assert_eq!(tag_pairs(&ctx.metadata), expected, "{} metadata", f.name);
        let packets = read_packets(&mut demux, &mut ctx, &mut io);
        assert_eq!(&packets[..], f.packets, "{} packets", f.name);
        let par = &ctx.streams[0].codecpar;
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE, "{}", f.name);
        assert_eq!(par.sample_rate, 8000, "{}", f.name);
        assert_eq!(par.ch_layout.nb_channels, 1, "{}", f.name);
        assert_eq!(par.block_align, 2, "{}", f.name);
        // wavdec.c sample_count -> st->duration; ffprobe reports duration_ts.
        assert_eq!(ctx.streams[0].duration, f.duration, "{} duration", f.name);
    }
}

/// `sample_count` oracle: real WAV files muxed by ffmpeg 9.1 (see module
/// docs) whose ffprobe `duration_ts` is wavdec.c's sample_count.
#[test]
fn demux_sample_count_matches_ffprobe() {
    let fixtures: &[(&str, &[u8], i32, i32, i64)] = &[
        // fact 400 is rejected (8192 bits / 400 / 2 ch > 4 + 1), then the
        // data-size path yields 1024.
        (
            "adpcm_ms_stereo.wav",
            include_bytes!("sample_count/adpcm_ms_stereo.wav"),
            AV_CODEC_ID_ADPCM_MS,
            2,
            1024,
        ),
        // fact 400 rejected, data-size path: 8192 / 4 = 2048.
        (
            "adpcm_ima_mono.wav",
            include_bytes!("sample_count/adpcm_ima_mono.wav"),
            AV_CODEC_ID_ADPCM_IMA_WAV,
            1,
            2048,
        ),
        // WAVE_FORMAT_EXTENSIBLE PCM u8 3ch: 1200 * 8 / (3 * 8) = 400.
        (
            "pcm_u8_3ch.wav",
            include_bytes!("sample_count/pcm_u8_3ch.wav"),
            AV_CODEC_ID_PCM_U8,
            3,
            400,
        ),
    ];
    for (name, bytes, codec, channels, duration) in fixtures {
        let (ctx, _, _) = demux(bytes);
        assert_eq!(ctx.streams[0].codecpar.codec_id, *codec, "{name} codec");
        assert_eq!(
            ctx.streams[0].codecpar.ch_layout.nb_channels, *channels,
            "{name} channels"
        );
        assert_eq!(
            ctx.streams[0].duration, *duration,
            "{name} duration (ffprobe duration_ts)"
        );
    }
}

/// Find `(payload_offset, size)` of the first top-level chunk with `tag`.
fn find_chunk(b: &[u8], tag: &[u8; 4]) -> Option<(usize, usize)> {
    let mut p = 12usize;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let size = u32::from_le_bytes([b[p + 4], b[p + 5], b[p + 6], b[p + 7]]) as usize;
        if id == tag {
            return Some((p + 8, size));
        }
        p += 8 + size + (size & 1);
    }
    None
}

#[test]
fn mux_list_info_byte_identical_to_ffmpeg() {
    let oracle = FIXTURES[0].bytes;
    let (data_off, data_len) = find_chunk(oracle, b"data").expect("data chunk");

    // Deliberately scrambled insertion order: the muxer writes in riff_tags
    // table order, not dictionary order.
    let mut meta: Option<AVDictionary> = None;
    for (k, v) in [
        ("title", "Hello"),
        ("track", "3"),
        ("artist", "World"),
        ("encoded_by", "Me"),
        ("comment", "A comment"),
        ("timecode", "01:02:03:04"),
        ("copyright", "(c) 2026"),
        ("album", "An Album"),
        ("date", "2024-12-19"),
        ("language", "eng"),
        ("genre", "Rock"),
    ] {
        av_dict_set(&mut meta, Some(k), Some(v), 0);
    }

    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        st.time_base = AVRational::new(1, 8000);
    }
    ctx.metadata = meta;

    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.write_header(&mut ctx, &mut io).expect("write_header");
    let converted = tag_pairs(&ctx.metadata);
    assert!(
        converted.iter().all(|(k, _)| k.starts_with('I')),
        "metadata converted in place: {converted:?}"
    );
    let data_pos = mux.data_pos();

    let mut pkt = AVPacket::new(&oracle[data_off..data_off + data_len]);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 64;
    pkt.time_base = AVRational::new(1, 8000);
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");

    let mut out = io.into_bytes();
    patch_sizes(&mut out, data_pos);
    assert_eq!(out, oracle, "muxed WAV is not byte-identical to ffmpeg 9.1");
}

#[test]
fn mux_without_metadata_writes_no_list() {
    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
    }
    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let b = io.into_bytes();
    assert!(!b.windows(4).any(|w| w == b"LIST"));
    assert!(b.windows(4).any(|w| w == b"data"));
}

/// Assemble a minimal RIFF/WAVE file with the given chunks after `fmt `.
fn build_wav(extra: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
    fmt.extend_from_slice(&1u16.to_le_bytes()); // mono
    fmt.extend_from_slice(&8000u32.to_le_bytes());
    fmt.extend_from_slice(&16000u32.to_le_bytes());
    fmt.extend_from_slice(&2u16.to_le_bytes());
    fmt.extend_from_slice(&16u16.to_le_bytes());

    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    body.extend_from_slice(&fmt);
    for (tag, payload) in extra {
        body.extend_from_slice(*tag);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() & 1 != 0 {
            body.push(0);
        }
    }
    body.extend_from_slice(b"data");
    body.extend_from_slice(&4u32.to_le_bytes());
    body.extend_from_slice(&1i16.to_le_bytes());
    body.extend_from_slice(&2i16.to_le_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn demux_list_with_non_info_type_is_skipped() {
    let wav = build_wav(&[(b"LIST", b"adtl\x04\x00\x00\x00")]);
    let (mut ctx, mut demux, mut io) = demux(&wav);
    assert!(tag_pairs(&ctx.metadata).is_empty());
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 1);
}

#[test]
fn demux_list_shorter_than_four_returns_invalid_data() {
    let wav = build_wav(&[(b"LIST", b"IN")]);
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new("short.wav");
    let mut io = MemoryIo::from_slice(&wav);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn demux_truncated_info_subchunk_is_ignored_like_upstream() {
    // LIST/INFO payload: "INAM" + a bogus 100-byte size. ff_read_riff_info
    // fails (backstep recovery also fails) but wav_read_header ignores the
    // return value, so the file still demuxes with no metadata.
    let mut payload = Vec::new();
    payload.extend_from_slice(b"INFO");
    payload.extend_from_slice(b"INAM");
    payload.extend_from_slice(&100u32.to_le_bytes());
    let wav = build_wav(&[(b"LIST", &payload)]);
    let (mut ctx, mut demux, mut io) = demux(&wav);
    assert!(tag_pairs(&ctx.metadata).is_empty());
    assert_eq!(read_packets(&mut demux, &mut ctx, &mut io).len(), 1);
}

/// `bext` muxer oracle: the same metadata ffmpeg 9.1 was given for
/// `bext/bext.wav`, through our `write_bext_chunk` + header/trailer.
#[test]
fn mux_bext_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("bext/bext.wav");
    let (data_off, data_len) = find_chunk(oracle, b"data").expect("data chunk");

    let mut meta: Option<AVDictionary> = None;
    for (k, v) in [
        ("description", "A description"),
        ("originator", "Orig"),
        ("originator_reference", "OrigRef"),
        ("origination_date", "2024-12-19"),
        ("origination_time", "01:02:03"),
        ("time_reference", "123456"),
        ("umid", "0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"),
        ("coding_history", "A=PCM,F=8000,W=16,M=mono"),
    ] {
        av_dict_set(&mut meta, Some(k), Some(v), 0);
    }

    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        st.time_base = AVRational::new(1, 8000);
    }
    ctx.metadata = meta;

    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.set_write_bext(true);
    mux.write_header(&mut ctx, &mut io).expect("write_header");
    let data_pos = mux.data_pos();

    let mut pkt = AVPacket::new(&oracle[data_off..data_off + data_len]);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 64;
    pkt.time_base = AVRational::new(1, 8000);
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");

    let mut out = io.into_bytes();
    patch_sizes(&mut out, data_pos);
    assert_eq!(out, oracle, "muxed bext WAV is not byte-identical to ffmpeg 9.1");
}

/// Chapter oracle: `chapters/chapters.wav` (hand-built `cue ` + `adtl` `labl`,
/// see the module docs) must demux exactly as ffprobe 9.1 reports it.
#[test]
fn demux_cue_adtl_chapters_matches_ffprobe() {
    let bytes = include_bytes!("chapters/chapters.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);

    let expected: [(i64, i64, &str); 3] = [(1, 800, "Intro"), (3, 1600, "Middle"), (7, 3200, "End")];
    assert_eq!(ctx.chapters.len(), expected.len(), "chapter count");
    for (ch, (id, start, title)) in ctx.chapters.iter().zip(expected) {
        assert_eq!(ch.id, id, "chapter id");
        assert_eq!(ch.time_base, AVRational::new(1, 8000), "chapter time_base");
        assert_eq!(ch.start, start, "chapter start");
        // avpriv_new_chapter() stores AV_NOPTS_VALUE for the end.
        assert_eq!(ch.end, AV_NOPTS_VALUE, "chapter end");
        assert_eq!(
            ch.metadata,
            vec![("title".to_string(), title.to_string())],
            "chapter title"
        );
    }

    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets, vec![(4, 0, 0, 2, 194)]);
    // 4 bytes of s16 mono -> sample_count = 32 / 16 = 2 (ffprobe duration_ts).
    assert_eq!(ctx.streams[0].duration, 2);
}

/// `cue ` chunk payload: per entry (dwName, dwPosition, 'data', dwChunkStart,
/// dwBlockAlign, dwSampleOffset).
fn cue_chunk(entries: &[(u32, u32)]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (id, off) in entries {
        p.extend_from_slice(&id.to_le_bytes());
        p.extend_from_slice(&off.to_le_bytes());
        p.extend_from_slice(b"data");
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&off.to_le_bytes());
    }
    p
}

/// `LIST`/`adtl` payload with one `labl` subchunk per entry (padded).
fn adtl_chunk(entries: &[(u32, &str)]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"adtl");
    for (id, text) in entries {
        let mut lab = Vec::new();
        lab.extend_from_slice(&id.to_le_bytes());
        lab.extend_from_slice(text.as_bytes());
        lab.push(0);
        p.extend_from_slice(b"labl");
        p.extend_from_slice(&(lab.len() as u32).to_le_bytes());
        p.extend_from_slice(&lab);
        if lab.len() & 1 != 0 {
            p.push(0);
        }
    }
    p
}

/// wavdec.c only consumes `adtl` when at least one chapter already exists:
/// an `adtl` before `cue ` attaches nothing.
#[test]
fn demux_adtl_before_cue_is_ignored() {
    let adtl = adtl_chunk(&[(1, "Early")]);
    let cue = cue_chunk(&[(1, 800)]);
    let wav = build_wav(&[(b"LIST", &adtl), (b"cue ", &cue)]);
    let (ctx, _, _) = demux(&wav);
    assert_eq!(ctx.chapters.len(), 1);
    assert_eq!(ctx.chapters[0].start, 800);
    assert!(ctx.chapters[0].metadata.is_empty(), "no title before cue");
}

/// Two cue entries with the same id update the same chapter in place.
#[test]
fn demux_duplicate_cue_id_replaces_chapter() {
    let cue = cue_chunk(&[(5, 100), (5, 200)]);
    let wav = build_wav(&[(b"cue ", &cue)]);
    let (ctx, _, _) = demux(&wav);
    assert_eq!(ctx.chapters.len(), 1);
    assert_eq!(ctx.chapters[0].id, 5);
    assert_eq!(ctx.chapters[0].start, 200);
}

/// An odd-length `labl` payload is followed by a pad byte; the next `labl`
/// must still be read correctly (wavdec skips to the next even offset).
#[test]
fn demux_adtl_odd_label_padding() {
    let cue = cue_chunk(&[(1, 10), (2, 20)]);
    let adtl = adtl_chunk(&[(1, "Odd!"), (2, "Even")]);
    let wav = build_wav(&[(b"cue ", &cue), (b"LIST", &adtl)]);
    let (ctx, _, _) = demux(&wav);
    assert_eq!(ctx.chapters.len(), 2);
    assert_eq!(ctx.chapters[0].metadata, vec![("title".to_string(), "Odd!".to_string())]);
    assert_eq!(ctx.chapters[1].metadata, vec![("title".to_string(), "Even".to_string())]);
}

/// RF64 muxer oracle: the `-rf64 always` header plus the
/// `wav_write_trailer` ds64 rewrite must reproduce ffmpeg 9.1's file byte for
/// byte (riff size 200, data size 128, sample count 64, data size field -1).
#[test]
fn mux_rf64_always_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("rf64/rf64_always.wav");
    let (data_off, _) = find_chunk(oracle, b"data").expect("data chunk");
    // The on-disk data size is 0xFFFFFFFF; the payload runs to EOF.
    let payload = &oracle[data_off..];

    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        st.time_base = AVRational::new(1, 8000);
    }

    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.set_rf64(rustmpeg_formats_wav::mux::RF64_ALWAYS);
    mux.write_header(&mut ctx, &mut io).expect("write_header");

    let mut pkt = AVPacket::new(payload);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 64;
    pkt.time_base = AVRational::new(1, 8000);
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");

    let mut out = io.into_bytes();
    mux.patch_trailer(&mut out, &ctx.streams[0].codecpar, AVRational::new(1, 8000))
        .expect("patch_trailer");
    assert_eq!(out, oracle, "muxed RF64 WAV is not byte-identical to ffmpeg 9.1");
}

/// XMA2 oracle: hand-built XMA2-before-fmt file (see module docs) compared
/// against ffprobe 9.1's stream fields and packet.
#[test]
fn demux_xma2_matches_ffprobe() {
    let bytes = include_bytes!("xma2/xma2.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);
    {
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_XMA2, "codec");
        assert_eq!(st.codecpar.sample_rate, 48000, "rate");
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2, "channels");
        assert_eq!(st.codecpar.ch_layout.mask, 0, "layout unspecified");
        assert_eq!(st.codecpar.block_align, 2048, "XMA block align");
        assert_eq!(st.codecpar.extradata.len(), 36, "extradata = whole XMA2 tag");
        assert_eq!(st.time_base, AVRational::new(1, 48000), "time base");
        assert_eq!(st.duration, 960, "duration from the XMA2 tag");
    }
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    // ffprobe: one packet size=8 pos=88 with no pts/duration (upstream
    // wav_read_packet sets neither; this port reports the accumulated sample
    // position 0 and a block-align duration of 0).
    assert_eq!(packets, vec![(8, 0, 0, 0, 88)]);
}

/// SMV0 oracle: hand-built SMV file (`tests/smv/smv.wav`: RIFF/WAVE,
/// fmt (PCM s16 mono 8 kHz), 16-byte `data`, then an `SMV0` chunk whose size
/// field is the ASCII "0200" (`MKTAG('0','2','0','0')`) and whose payload is
/// version 0, 320x240, `size1` 13, block size 32, 25 fps, 100 frames,
/// 2 frames/JPEG, followed by two 32-byte blocks (u24 size + fake JPEG).
/// ffprobe 9.1 reports a second stream `smvjpeg` 320x240, `tbn 25`,
/// `duration_ts 100`, `extradata_size 4`.
///
/// Packet-level note: ffprobe only surfaces the audio packet for this file.
/// The SMVJPEG stream cannot be fully opened (the fake JPEG has no valid
/// pixel format), so the packets consumed during `avformat_find_stream_info`
/// are dropped by the generic layer. The wavdec-level packet sequence is
/// asserted here instead.
#[test]
fn demux_smv0_matches_ffprobe() {
    let bytes = include_bytes!("smv/smv.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);
    assert_eq!(ctx.streams.len(), 2, "audio + SMV video stream");
    let vst = &ctx.streams[1];
    assert_eq!(vst.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(vst.codecpar.codec_id, AV_CODEC_ID_SMVJPEG);
    assert_eq!((vst.codecpar.width, vst.codecpar.height), (320, 240));
    assert_eq!(vst.time_base, AVRational::new(1, 25), "avpriv_set_pts_info(vst, 32, 1, 25)");
    assert_eq!(vst.duration, 100, "video duration");
    assert_eq!(vst.codecpar.extradata, 2u32.to_le_bytes(), "frames per jpeg");
    // The audio stream's wavdec-level duration is 8 samples; ffprobe shows
    // its duration_ts as 32000 instead because fill_all_stream_timings()
    // overwrites it with the 4-second container duration (a generic-layer
    // behavior, not wavdec.c).
    assert_eq!(ctx.streams[0].duration, 8, "audio duration from the data size");

    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(
        packets,
        vec![(10, 0, 0, 2, 99), (16, 0, 0, 8, 44), (12, 2, 2, 2, 131)],
        "video block 0, audio packet, video block 1 (wavdec interleaving)"
    );
}

/// SPDIF oracle: `set_spdif` probes the data chunk of a PCM-tagged WAV,
/// adopts the IEC 61937 codec and routes packet reading to
/// `ff_spdif_read_packet` (see the module docs for how the fixture was made
/// and the exact ffprobe 9.1 values).
#[test]
fn demux_spdif_matches_ffprobe() {
    let bytes = include_bytes!("spdif/spdif.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);

    {
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AC3, "detected codec");
        assert_eq!(st.codecpar.codec_tag, 0x0001, "fmt tag stays PCM tag 1");
        assert_eq!(st.codecpar.sample_rate, 48000, "sample rate");
        // The WAV fmt chunk says stereo; ffprobe displays mono because its
        // stream-info probe decodes the AC3 and replaces the channel count.
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2, "channels from fmt");
        assert_eq!(st.codecpar.block_align, 4, "block align");
        assert_eq!(st.time_base, AVRational::new(1, 48000), "time base");
        // wavdec.c's sample_count from the PCM data size: 24576*8/(2*16).
        assert_eq!(st.duration, 6144, "duration_ts");
    }
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(
        packets,
        vec![
            (768, 0, 0, 1536, 44),
            (768, 1536, 1536, 1536, 6188),
            (768, 3072, 3072, 1536, 12332),
            (768, 4608, 4608, 1536, 18476),
        ],
        "ffprobe -fflags noparse packets (size, pts, dts, duration, pos)"
    );
    // ff_spdif_read_packet sets s->bit_rate to the 16-bit stereo PCM rate
    // when it is still zero (on the first packet).
    assert_eq!(ctx.bit_rate, 2 * 16 * 48000, "container bit_rate");

    // Packet payloads after ff_spdif_bswap_buf16 are byte-identical to the
    // AC3 elementary stream ffmpeg 9.1 extracts from the fixture.
    let (mut ctx2, mut demux2, mut io2) = self::demux(bytes);
    let mut payload = Vec::new();
    loop {
        match demux2.read_packet(&mut ctx2, &mut io2) {
            Ok(p) => {
                assert_eq!(p.stream_index, 0);
                payload.extend_from_slice(p.data());
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(payload.as_slice(), include_bytes!("spdif/ac3.ac3"));
}

/// ID3 chunk oracle: v2.4 tag (with PRIV, APIC, CHAP) before `data`; tags,
/// attached-pic stream, chapter and audio packet all match ffprobe 9.1.
#[test]
fn demux_id3_meta_matches_ffprobe() {
    let bytes = include_bytes!("id3/id3_meta.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);

    let expected: Vec<(String, String)> = [
        ("title", "Hello ID3"),
        ("artist", "The Artist"),
        ("album", "Test Album"),
        ("date", "2024-12-19"),
        ("comment-eng", "A comment"),
        ("id3v2_priv.owner", "A\\x00\\x5c\\xff"),
    ]
    .iter()
    .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
    .collect();
    assert_eq!(tag_pairs(&ctx.metadata), expected, "format tags");

    assert_eq!(ctx.chapters.len(), 1, "chapter count");
    {
        let ch = &ctx.chapters[0];
        assert_eq!(ch.id, 0, "chapter id");
        assert_eq!(ch.time_base, AVRational::new(1, 1000), "chapter time_base");
        assert_eq!(ch.start, 0, "chapter start");
        assert_eq!(ch.end, 500, "chapter end");
        assert_eq!(
            ch.metadata,
            vec![("title".to_string(), "Chapter One".to_string())],
            "chapter title (nested TIT2 overrides element id)"
        );
    }

    assert_eq!(ctx.streams.len(), 2, "audio + attached picture");
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
    {
        let st = &ctx.streams[1];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
        assert_eq!(st.disposition & disposition::ATTACHED_PIC, disposition::ATTACHED_PIC);
        assert_eq!(
            st.metadata,
            vec![
                ("title".to_string(), "cover".to_string()),
                ("comment".to_string(), "Cover (front)".to_string()),
            ],
            "attached pic metadata"
        );
        let pic = st.attached_pic.as_ref().expect("attached_pic");
        assert_eq!(pic.size(), 24, "PNG signature + 16 payload bytes");
        assert_eq!(
            &pic.data()[..8],
            b"\x89PNG\r\n\x1a\n",
            "PNG signature sets codec_id"
        );
    }

    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets, vec![(128, 0, 0, 64, 294)], "audio packet");
}

/// The same ID3v2.4 tag after `data` is found by the post-data chunk scan
/// and produces the same metadata, chapters and attached picture.
#[test]
fn demux_id3_meta_after_data_matches_ffprobe() {
    let bytes = include_bytes!("id3/id3_meta_after.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);
    let keys: Vec<(String, String)> = tag_pairs(&ctx.metadata);
    assert_eq!(
        keys,
        vec![
            ("title".to_string(), "Hello ID3".to_string()),
            ("artist".to_string(), "The Artist".to_string()),
            ("album".to_string(), "Test Album".to_string()),
            ("date".to_string(), "2024-12-19".to_string()),
            ("comment-eng".to_string(), "A comment".to_string()),
            ("id3v2_priv.owner".to_string(), "A\\x00\\x5c\\xff".to_string()),
        ],
        "format tags"
    );
    assert_eq!(ctx.chapters.len(), 1);
    assert_eq!(ctx.chapters[0].start, 0);
    assert_eq!(ctx.chapters[0].end, 500);
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!(
        read_packets(&mut demux, &mut ctx, &mut io),
        vec![(128, 0, 0, 64, 44)]
    );
}

/// ID3v2.3 date merge (`TYER`/`TDAT`/`TIME` -> `date`) in a trailing `ID3 `
/// chunk, plus the lowercase `id3 ` chunk tag.
#[test]
fn demux_id3_v23_and_lowercase_chunk_matches_ffprobe() {
    for bytes in [
        &include_bytes!("id3/id3_v23.wav")[..],
        &include_bytes!("id3/id3_lower.wav")[..],
    ] {
        let (mut ctx, mut demux, mut io) = demux(bytes);
        assert_eq!(
            tag_pairs(&ctx.metadata),
            vec![
                ("title".to_string(), "Hello v23".to_string()),
                ("date".to_string(), "2024-12-19 01:02".to_string()),
            ]
        );
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.chapters.len(), 0);
        assert_eq!(
            read_packets(&mut demux, &mut ctx, &mut io),
            vec![(128, 0, 0, 64, 44)]
        );
    }
}

/// `(riff_size, data_size, sample_count)` from a `ds64` chunk payload.
fn ds64_fields(bytes: &[u8]) -> Option<(u64, u64, u64)> {
    find_chunk(bytes, b"ds64").map(|(o, _)| {
        (
            u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()),
            u64::from_le_bytes(bytes[o + 8..o + 16].try_into().unwrap()),
            u64::from_le_bytes(bytes[o + 16..o + 24].try_into().unwrap()),
        )
    })
}

/// Demux an ffmpeg-produced WAV/RF64 fixture and remux it with the given muxer
/// configuration. The packet duration is taken from the `fact` chunk (or the
/// `ds64` sample count when `fact` is the RF64 `-1` placeholder, else the
/// demuxed stream duration), exactly like the muxer's input.
fn remux_fixture(bytes: &[u8], configure: impl FnOnce(&mut WavMuxer)) -> Vec<u8> {
    let (ctx, _, _) = demux(bytes);
    let par = ctx.streams[0].codecpar.clone();
    let tb = ctx.streams[0].time_base;
    let (data_off, data_size_on_disk) = find_chunk(bytes, b"data").expect("data chunk");
    let data_size = if data_size_on_disk == u32::MAX as usize {
        ds64_fields(bytes).expect("ds64").1 as usize
    } else {
        data_size_on_disk
    };
    let payload = &bytes[data_off..data_off + data_size];
    let fact = find_chunk(bytes, b"fact").map(|(o, _)| {
        u64::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3], 0, 0, 0, 0])
    });
    let duration = match fact {
        Some(v) if v != u64::from(u32::MAX) => v as i64,
        Some(_) => ds64_fields(bytes).expect("ds64 sample count").2 as i64,
        None => match ds64_fields(bytes) {
            Some((_, _, sc)) => sc as i64,
            None => ctx.streams[0].duration,
        },
    };

    let mut c2 = AVFormatContext::new("out.wav");
    c2.metadata = ctx.metadata.clone();
    {
        let st = c2.new_stream();
        st.codecpar = par.clone();
        st.time_base = tb;
    }
    c2.flags |= rustmpeg_format_core::context::flags::BITEXACT;
    let mut mux = WavMuxer::new();
    configure(&mut mux);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut c2, &mut io).expect("write_header");
    let mut pkt = AVPacket::new(payload);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = duration;
    pkt.time_base = tb;
    mux.write_packet(&mut c2, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut c2, &mut io).expect("write_trailer");
    let mut out = io.into_bytes();
    mux.patch_trailer(&mut out, &par, tb).expect("patch_trailer");
    out
}

/// `rf64/rf64_auto_fact.wav`: `-rf64 auto` with a `fact` sample count above
/// `UINT32_MAX` forces the RF64 rewrite even though the file is tiny; the
/// rewritten header is `RF64` + 28-byte `ds64` and the `fmt ` chunk moves
/// after `ds64` (overwriting the reserved `JUNK`).
#[test]
fn mux_rf64_auto_fact_overflow_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("rf64/rf64_auto_fact.wav");
    assert_eq!(&oracle[0..4], b"RF64");
    assert_eq!(&oracle[8..12], b"WAVE");
    assert_eq!(&oracle[12..16], b"ds64");
    let (riff, data, samples) = ds64_fields(oracle).expect("ds64");
    assert_eq!(riff, oracle.len() as u64 - 8);
    assert_eq!(data, 2400);
    assert_eq!(samples, 4_294_969_696);
    assert!(samples > u64::from(u32::MAX));
    let (fact_off, fact_size) = find_chunk(oracle, b"fact").expect("fact");
    assert_eq!(fact_size, 4);
    assert_eq!(&oracle[fact_off..fact_off + 4], &u32::MAX.to_le_bytes());
    let (data_off, data_size) = find_chunk(oracle, b"data").expect("data");
    assert_eq!(data_size as u32, u32::MAX);
    assert_eq!(data_off as u64 + data, oracle.len() as u64);

    let (ctx, _, _) = demux(oracle);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_ALAW);
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 1);
    // wavdec recomputes the exact-bit PCM count from data size: 2400*8/8.
    assert_eq!(ctx.streams[0].duration, 2400);

    let out = remux_fixture(oracle, |mux| mux.set_rf64(RF64_AUTO));
    assert_eq!(
        out, oracle,
        "RF64_AUTO fact-overflow WAV is not byte-identical to ffmpeg 9.1"
    );

    // Without RF64_AUTO (default RF64_NEVER) the same input stays RIFF and
    // only keeps the first u32 of the sample count in `fact`.
    let out = remux_fixture(oracle, |_| {});
    assert_eq!(&out[0..4], b"RIFF");
}

/// `rf64/rf64_auto_peak.wav`: `-rf64 auto -write_peak on` on a small file
/// stays RIFF, keeps the 36-byte `JUNK` reservation and appends `levl` after
/// `data`.
#[test]
fn mux_rf64_auto_peak_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("rf64/rf64_auto_peak.wav");
    assert_eq!(&oracle[0..4], b"RIFF");
    assert!(find_chunk(oracle, b"JUNK").is_some());
    assert!(find_chunk(oracle, b"levl").is_some());
    let (ctx, _, _) = demux(oracle);
    assert_eq!(ctx.streams[0].duration, 400);
    let out = remux_fixture(oracle, |mux| {
        mux.set_rf64(RF64_AUTO);
        mux.set_write_peak(PEAK_ON);
    });
    assert_eq!(
        out, oracle,
        "RF64_AUTO peak WAV is not byte-identical to ffmpeg 9.1"
    );
}

/// `rf64/rf64_always_peak.wav`: ds64 + `fmt ` rewrite in the trailer with a
/// `levl` chunk after the data.
#[test]
fn mux_rf64_always_peak_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("rf64/rf64_always_peak.wav");
    assert_eq!(&oracle[0..4], b"RF64");
    let (riff, data, samples) = ds64_fields(oracle).expect("ds64");
    assert_eq!(riff, oracle.len() as u64 - 8);
    assert_eq!(data, 800);
    assert_eq!(samples, 400);
    // `find_chunk` cannot walk past a 0xFFFFFFFF data size, so scan raw.
    assert!(oracle.windows(4).any(|w| w == b"levl"));
    let out = remux_fixture(oracle, |mux| {
        mux.set_rf64(RF64_ALWAYS);
        mux.set_write_peak(PEAK_ON);
    });
    assert_eq!(
        out, oracle,
        "RF64_ALWAYS peak WAV is not byte-identical to ffmpeg 9.1"
    );
}

/// `rf64/rf64_auto_8bitpeak.wav`: `RF64_AUTO` + `peak_format 1` + `peak_ppv
/// 2` on 8-bit PCM (`peak_bps == 1`, no `/256` scaling).
#[test]
fn mux_rf64_auto_8bit_peak_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("rf64/rf64_auto_8bitpeak.wav");
    assert_eq!(&oracle[0..4], b"RIFF");
    assert!(find_chunk(oracle, b"JUNK").is_some());
    let (ctx, _, _) = demux(oracle);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_U8);
    let out = remux_fixture(oracle, |mux| {
        mux.set_rf64(RF64_AUTO);
        mux.set_write_peak(PEAK_ON);
        mux.set_peak_format(PEAK_FORMAT_UINT8);
        mux.set_peak_ppv(2);
    });
    assert_eq!(
        out, oracle,
        "RF64_AUTO 8-bit peak WAV is not byte-identical to ffmpeg 9.1"
    );
}

/// `rf64/rf64_auto_peakonly.wav`: `wav_init` silently turns `RF64_AUTO` into
/// `RF64_NEVER` for peak-only output, so the file is `RIFF`/`WAVE` followed
/// by the `levl` chunk only (no `fmt `, no `data`).
#[test]
fn mux_rf64_auto_peakonly_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("rf64/rf64_auto_peakonly.wav");
    assert_eq!(&oracle[0..4], b"RIFF");
    assert_eq!(&oracle[8..12], b"WAVE");
    assert_eq!(&oracle[12..16], b"levl");
    assert!(find_chunk(oracle, b"fmt ").is_none());
    assert!(find_chunk(oracle, b"data").is_none());
    // The audio payload is not stored in a peak-only file; the same 0.05 s
    // sine samples are in rf64_auto_peak.wav's data chunk.
    let peak_on = include_bytes!("rf64/rf64_auto_peak.wav");
    let (data_off, data_len) = find_chunk(peak_on, b"data").expect("data");
    let payload = &peak_on[data_off..data_off + data_len];
    assert_eq!(payload.len(), 800);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
    par.codec_tag = 0x0001;
    par.sample_rate = 8000;
    par.ch_layout = ChannelLayout {
        mask: 0,
        nb_channels: 1,
    };
    par.block_align = 2;
    par.format = AV_SAMPLE_FMT_S16;
    let tb = AVRational::new(1, 8000);
    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = par.clone();
        st.time_base = tb;
    }
    ctx.flags |= rustmpeg_format_core::context::flags::BITEXACT;
    let mut mux = WavMuxer::new();
    mux.set_rf64(RF64_AUTO);
    mux.set_write_peak(PEAK_ONLY);
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).expect("write_header");
    let mut pkt = AVPacket::new(payload);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 400;
    pkt.time_base = tb;
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");
    let mut out = io.into_bytes();
    mux.patch_trailer(&mut out, &par, tb).expect("patch_trailer");
    assert_eq!(
        out, oracle,
        "RF64_AUTO peak-only WAV is not byte-identical to ffmpeg 9.1"
    );
}

/// `heaac/heaac_1610.wav`: HEAACWAVEFORMAT (`codec_tag 0x1610`) mux oracle.
/// The demuxer and muxer both keep the raw AAC extradata (wPayloadType 0).
#[test]
fn mux_heaac_tag_1610_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("heaac/heaac_1610.wav");
    let (ctx, _, _) = demux(oracle);
    let par = &ctx.streams[0].codecpar;
    assert_eq!(par.codec_id, AV_CODEC_ID_AAC);
    assert_eq!(par.codec_tag, 0x1610);
    assert_eq!(par.sample_rate, 48000);
    assert_eq!(par.ch_layout.nb_channels, 2);
    assert!(!par.extradata.is_empty());
    // fmt chunk: tag 0x1610, cbSize = extradata_size + 12, wPayloadType = 0.
    let (fmt_off, _) = find_chunk(oracle, b"fmt ").expect("fmt");
    assert_eq!(&oracle[fmt_off..fmt_off + 2], &0x1610u16.to_le_bytes());
    let cb_size = u16::from_le_bytes([oracle[fmt_off + 16], oracle[fmt_off + 17]]);
    assert_eq!(i32::from(cb_size), par.extradata.len() as i32 + 12);
    assert_eq!(&oracle[fmt_off + 18..fmt_off + 20], &0u16.to_le_bytes());

    let out = remux_fixture(oracle, |_| {});
    assert_eq!(
        out, oracle,
        "HEAAC 0x1610 WAV is not byte-identical to ffmpeg 9.1"
    );
}

/// `peak/peak_*.wav`: peak envelope variants (stereo, 8-bit PCM, uint8 on
/// 16-bit audio, uint16/ppv1 with block size 100) byte-identical to ffmpeg
/// 9.1.
#[test]
fn mux_peak_variants_byte_identical_to_ffmpeg() {
    let cases: &[(&[u8], i32, i32, i32)] = &[
        (
            include_bytes!("peak/peak_stereo.wav"),
            PEAK_FORMAT_UINT16,
            2,
            256,
        ),
        (
            include_bytes!("peak/peak_u8.wav"),
            PEAK_FORMAT_UINT8,
            1,
            256,
        ),
        (
            include_bytes!("peak/peak_s16_fmt1_ppv2.wav"),
            PEAK_FORMAT_UINT8,
            2,
            256,
        ),
        (
            include_bytes!("peak/peak_ppv1.wav"),
            PEAK_FORMAT_UINT16,
            1,
            100,
        ),
    ];
    for &(oracle, format, ppv, block) in cases {
        assert!(find_chunk(oracle, b"levl").is_some());
        let out = remux_fixture(oracle, |mux| {
            mux.set_write_peak(PEAK_ON);
            mux.set_peak_format(format);
            mux.set_peak_ppv(ppv);
            mux.set_peak_block_size(block);
        });
        assert_eq!(
            out, oracle,
            "peak format {format} ppv {ppv} block {block} WAV is not byte-identical to ffmpeg 9.1"
        );
    }
}

/// `strict/layout_downmix_*.wav`: `ff_put_wav_header` writes the 32-bit
/// channel mask in WAVEFORMATEXTENSIBLE only when it fits in 18 bits, unless
/// `s->strict_std_compliance < FF_COMPLIANCE_NORMAL` (`-strict -1` / `-2`).
/// The 2-channel "downmix" layout has mask 0x60000000 (bits 29|30).
#[test]
fn mux_strict_compliance_channelmask_byte_identical_to_ffmpeg() {
    let normal = include_bytes!("strict/layout_downmix_normal.wav");
    let unofficial = include_bytes!("strict/layout_downmix_unofficial.wav");
    assert_eq!(normal.len(), unofficial.len());

    // Demux sees the mask only in the unofficial fixture.
    let (ctx_n, _, _) = demux(normal);
    assert_eq!(ctx_n.streams[0].codecpar.ch_layout.nb_channels, 2);
    assert_eq!(ctx_n.streams[0].codecpar.ch_layout.mask, 0);
    let (ctx_u, _, _) = demux(unofficial);
    assert_eq!(ctx_u.streams[0].codecpar.ch_layout.nb_channels, 2);
    assert_eq!(ctx_u.streams[0].codecpar.ch_layout.mask, 0x6000_0000);

    // The two ffmpeg files differ only in byte 43 (dwChannelMask = 0 vs
    // 0x60000000 at fmt payload offset 8 -> file offset 40..44).
    let diffs: Vec<usize> = (0..normal.len())
        .filter(|&i| normal[i] != unofficial[i])
        .collect();
    assert_eq!(diffs, vec![43]);
    assert_eq!(&normal[40..44], &0u32.to_le_bytes());
    assert_eq!(&unofficial[40..44], &0x6000_0000u32.to_le_bytes());

    // Default (FF_COMPLIANCE_NORMAL) writes a zero mask and reproduces the
    // -strict 0 file byte for byte.
    let out = remux_fixture(unofficial, |_| {});
    assert_eq!(
        out, normal,
        "strict 0 downmix WAV is not byte-identical to ffmpeg 9.1"
    );
    // A stricter setting still zeroes the mask (same bytes).
    let out = remux_fixture(unofficial, |mux| mux.set_strict_std_compliance(FF_COMPLIANCE_STRICT));
    assert_eq!(out, normal);

    // UNOFFICIAL / EXPERIMENTAL write the raw 0x60000000 mask and reproduce
    // the -strict -2 file byte for byte.
    for compliance in [FF_COMPLIANCE_UNOFFICIAL, FF_COMPLIANCE_EXPERIMENTAL] {
        let out =
            remux_fixture(unofficial, |mux| mux.set_strict_std_compliance(compliance));
        assert_eq!(
            out, unofficial,
            "strict {compliance} downmix WAV is not byte-identical to ffmpeg 9.1"
        );
        // The mask lives at fmt payload offset 8 (file offset 40).
        assert_eq!(&out[40..44], &0x6000_0000u32.to_le_bytes());
    }

    // Demuxing the -strict 0 file loses the native mask (upstream
    // av_channel_layout_from_mask(0) fails and leaves UNSPEC), so remuxing it
    // as plain PCMWAVEFORMAT matches `ffmpeg -i normal.wav -c:a copy` which
    // also drops WAVEFORMATEXTENSIBLE.
    let out = remux_fixture(normal, |mux| {
        mux.set_strict_std_compliance(FF_COMPLIANCE_NORMAL)
    });
    assert_eq!(&out[12..16], b"fmt ");
    assert_eq!(&out[16..20], &16u32.to_le_bytes());
    assert_eq!(&out[20..22], &1u16.to_le_bytes());
    assert_eq!(out.len(), normal.len() - 24);
}
