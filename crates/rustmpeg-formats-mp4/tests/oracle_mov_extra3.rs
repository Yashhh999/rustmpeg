//! Oracle tests for the `movenccenc.c` port (FFmpeg release/9.1) against real
//! files produced by the system FFmpeg 9.1.
//!
//! Fixtures (`tests/movenccenc/`), all written by the system `ffmpeg`:
//! * `aac_plain.m4a` / `aac_cenc.m4a` – the same 0.5 s AAC-LC stream muxed
//!   plain and with `-encryption_scheme cenc-aes-ctr` (no subsamples).
//! * `h264_plain.mp4` / `h264_cenc.mp4` – the same x264 stream muxed plain and
//!   encrypted (subsample mode, length-prefixed NAL units).
//! * `av1.ivf` / `av1_cenc.mp4` – the libaom AV1 packets (IVF) muxed encrypted
//!   (subsample mode, AV1 OBU path).
//!
//! For every track the test
//! * re-encrypts each plaintext sample with [`MovMuxCencContext`] using the IV
//!   sequence stored in the file's `senc` box and requires the ciphertext to
//!   match the `mdat` bytes exactly,
//! * requires the accumulated auxiliary info to equal the `senc` payload and
//!   the `saiz` sizes,
//! * rewrites `senc`/`saio`/`saiz` and `sinf` at their original file offsets
//!   and requires byte-identical boxes.
//!
//! The key/KID are the fixed test values passed to the oracle `ffmpeg`.

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AAC, AV_CODEC_ID_AV1, AV_CODEC_ID_H264};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::aviobuf::{
    AVIOContext, DynBuffer, avio_close_dyn_buf, avio_open_dyn_buf, ffio_free_dyn_buf,
};
use rustmpeg_formats_mp4::movenc_ttml::{
    EMPTY_TTML_DOCUMENT, MOV_ISMV_TTML_TAG, MovMuxState, TtmlMuxer, TtmlTrack,
    ff_mov_generate_squashed_ttml_packet, mov_calculate_start_and_end_of_other_tracks,
    mov_write_ttml_document_from_queue,
};
use rustmpeg_formats_mp4::movenccenc::{
    MovMuxCencContext, ff_mov_cenc_av1_write_obus, ff_mov_cenc_avc_parse_nal_units,
    ff_mov_cenc_avc_write_nal_units, ff_mov_cenc_init, ff_mov_cenc_write_packet,
    ff_mov_cenc_write_sinf_tag, ff_mov_cenc_write_stbl_atoms, ff_nal_find_startcode,
};
use rustmpeg_util::aes_ctr::{av_aes_ctr_get_iv, av_aes_ctr_set_iv};
use rustmpeg_util::frame::AVPacket;
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational};

/// `-encryption_key 00112233445566778899aabbccddeeff`.
const KEY: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
/// `-encryption_kid 0123456789abcdef0123456789abcdef`.
const KID: [u8; 16] = [
    0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
];

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("movenccenc")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// ISO-BMFF box parsing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Boxy {
    typ: [u8; 4],
    start: usize,
    payload: usize,
    end: usize,
}

fn boxes(data: &[u8], start: usize, end: usize) -> Vec<Boxy> {
    let mut out = Vec::new();
    let mut p = start;
    while p + 8 <= end {
        let sz = be32(data, p) as usize;
        let typ: [u8; 4] = data[p + 4..p + 8].try_into().unwrap();
        let (size, hdr) = match sz {
            0 => (end - p, 8),
            1 => (
                u64::from_be_bytes(data[p + 8..p + 16].try_into().unwrap()) as usize,
                16,
            ),
            _ => (sz, 8),
        };
        assert!(size >= hdr && p + size <= end, "bad box size");
        out.push(Boxy {
            typ,
            start: p,
            payload: p + hdr,
            end: p + size,
        });
        p += size;
    }
    out
}

fn root(data: &[u8]) -> Boxy {
    Boxy {
        typ: *b"    ",
        start: 0,
        payload: 0,
        end: data.len(),
    }
}

fn find_box(data: &[u8], root: Boxy, path: &[&[u8; 4]]) -> Option<Boxy> {
    let mut cur = root;
    for name in path {
        cur = boxes(data, cur.payload, cur.end)
            .into_iter()
            .find(|b| &&b.typ == name)?;
    }
    Some(cur)
}

/// Find a box by path starting from an explicit byte range.
fn find_box_range(data: &[u8], start: usize, end: usize, path: &[&[u8; 4]]) -> Option<Boxy> {
    let mut cur = Boxy {
        typ: *b"    ",
        start,
        payload: start,
        end,
    };
    for name in path {
        cur = boxes(data, cur.payload, cur.end)
            .into_iter()
            .find(|b| &&b.typ == name)?;
    }
    Some(cur)
}

fn be16(d: &[u8], p: usize) -> u16 {
    u16::from_be_bytes(d[p..p + 2].try_into().unwrap())
}

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}

fn be64(d: &[u8], p: usize) -> u64 {
    u64::from_be_bytes(d[p..p + 8].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// MP4 track parsing
// ---------------------------------------------------------------------------

struct SencEntry {
    iv: [u8; 8],
    raw: Vec<u8>,
}

struct Track {
    handler: [u8; 4],
    sizes: Vec<u32>,
    samples: Vec<Vec<u8>>,
    senc: Vec<SencEntry>,
    saiz: Vec<u8>,
    saio: Vec<u64>,
    senc_offset: usize,
    senc_box_len: usize,
    sinf: Vec<u8>,
}

fn mp4_tracks(data: &[u8]) -> Vec<Track> {
    let moov = find_box(data, root(data), &[b"moov"]).expect("moov");
    let mut out = Vec::new();
    for trak in boxes(data, moov.payload, moov.end)
        .into_iter()
        .filter(|b| &b.typ == b"trak")
    {
        let hdlr = find_box(data, trak, &[b"mdia", b"hdlr"]).expect("hdlr");
        let handler: [u8; 4] = data[hdlr.payload + 8..hdlr.payload + 12]
            .try_into()
            .unwrap();
        let stbl = find_box(data, trak, &[b"mdia", b"minf", b"stbl"]).expect("stbl");

        let stsz = find_box(data, stbl, &[b"stsz"]).expect("stsz");
        let sample_size = be32(data, stsz.payload + 4);
        let count = be32(data, stsz.payload + 8) as usize;
        let sizes: Vec<u32> = if sample_size == 0 {
            (0..count)
                .map(|i| be32(data, stsz.payload + 12 + 4 * i))
                .collect()
        } else {
            vec![sample_size; count]
        };

        let chunks: Vec<u64> = if let Some(stco) = find_box(data, stbl, &[b"stco"]) {
            let n = be32(data, stco.payload + 4) as usize;
            (0..n)
                .map(|i| u64::from(be32(data, stco.payload + 8 + 4 * i)))
                .collect()
        } else {
            let co64 = find_box(data, stbl, &[b"co64"]).expect("stco/co64");
            let n = be32(data, co64.payload + 4) as usize;
            (0..n)
                .map(|i| be64(data, co64.payload + 8 + 8 * i))
                .collect()
        };

        let stsc = find_box(data, stbl, &[b"stsc"]).expect("stsc");
        let n = be32(data, stsc.payload + 4) as usize;
        let runs: Vec<(u32, u32)> = (0..n)
            .map(|i| {
                let p = stsc.payload + 8 + 12 * i;
                (be32(data, p), be32(data, p + 4))
            })
            .collect();

        let mut samples = Vec::with_capacity(count);
        let mut si = 0usize;
        for (ci, &chunk_off) in chunks.iter().enumerate() {
            let mut per_chunk = 1u32;
            for &(first, per) in &runs {
                if first as usize - 1 <= ci {
                    per_chunk = per;
                }
            }
            let mut off = chunk_off as usize;
            for _ in 0..per_chunk {
                if si >= sizes.len() {
                    break;
                }
                samples.push(data[off..off + sizes[si] as usize].to_vec());
                off += sizes[si] as usize;
                si += 1;
            }
        }
        assert_eq!(samples.len(), count, "sample table completeness");

        // senc / saiz / saio (present only in the encrypted file)
        let (senc, saiz, saio, senc_offset, senc_box_len) =
            if let Some(senc_box) = find_box(data, stbl, &[b"senc"]) {
                let flags = be32(data, senc_box.payload) & 0x00ff_ffff;
                let entries = be32(data, senc_box.payload + 4) as usize;
                let mut p = senc_box.payload + 8;
                let mut senc = Vec::with_capacity(entries);
                for _ in 0..entries {
                    let start = p;
                    let iv: [u8; 8] = data[p..p + 8].try_into().unwrap();
                    p += 8;
                    if flags & 2 != 0 {
                        let n = be16(data, p) as usize;
                        p += 2 + n * 6;
                    }
                    senc.push(SencEntry {
                        iv,
                        raw: data[start..p].to_vec(),
                    });
                }

                let saiz_box = find_box(data, stbl, &[b"saiz"]).expect("saiz");
                let default = data[saiz_box.payload + 4];
                let n = be32(data, saiz_box.payload + 5) as usize;
                let saiz = if default == 0 {
                    data[saiz_box.payload + 9..saiz_box.payload + 9 + n].to_vec()
                } else {
                    vec![default; n]
                };

                let saio_box = find_box(data, stbl, &[b"saio"]).expect("saio");
                let version = data[saio_box.payload];
                let n = be32(data, saio_box.payload + 4) as usize;
                let saio: Vec<u64> = (0..n)
                    .map(|i| {
                        if version == 0 {
                            u64::from(be32(data, saio_box.payload + 8 + 4 * i))
                        } else {
                            be64(data, saio_box.payload + 8 + 8 * i)
                        }
                    })
                    .collect();
                (
                    senc,
                    saiz,
                    saio,
                    senc_box.start,
                    senc_box.end - senc_box.start,
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), 0, 0)
            };

        // sinf inside the first stsd sample entry
        let stsd = find_box(data, stbl, &[b"stsd"]).expect("stsd");
        let entry = boxes(data, stsd.payload + 8, stsd.end)[0];
        let fixed = match &handler {
            b"vide" => 78,
            _ => 28,
        };
        let sinf = find_box_range(data, entry.payload + fixed, entry.end, &[b"sinf"])
            .map_or_else(Vec::new, |b| data[b.start..b.end].to_vec());

        out.push(Track {
            handler,
            sizes,
            samples,
            senc,
            saiz,
            saio,
            senc_offset,
            senc_box_len,
            sinf,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Shared per-track CENC check
// ---------------------------------------------------------------------------

/// `avcC` payload of the first video sample entry (children start after the
/// 78-byte `VisualSampleEntry` fixed fields).
fn avcc_of(data: &[u8]) -> Vec<u8> {
    let stsd = find_box(
        data,
        root(data),
        &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"],
    )
    .expect("stsd");
    let entry = boxes(data, stsd.payload + 8, stsd.end)[0];
    let b = find_box_range(data, entry.payload + 78, entry.end, &[b"avcC"]).expect("avcC");
    data[b.payload..b.end].to_vec()
}

/// Re-encrypt `plain` samples and compare with the `mdat` samples of the
/// encrypted file; checks auxiliary info, sizes and boxes too.
fn check_track(
    enc: &[u8],
    track: &Track,
    plain: &[Vec<u8>],
    codec_id: i32,
    use_subsamples: i32,
    avcc: Option<&[u8]>,
) {
    assert_eq!(plain.len(), track.samples.len(), "sample count");
    assert!(!track.senc.is_empty(), "encrypted track entries");
    // AES-CTR keeps the sample size; the AV1 path drops non-decomposed OBUs
    // (e.g. temporal delimiters), so it is checked through the return value.
    if codec_id != AV_CODEC_ID_AV1 {
        for (i, (p, e)) in plain.iter().zip(&track.samples).enumerate() {
            assert_eq!(p.len(), e.len(), "sample {i} size (CTR keeps the size)");
        }
    }

    let mut ctx = MovMuxCencContext::default();
    assert_eq!(
        ff_mov_cenc_init(&mut ctx, &KEY, use_subsamples, codec_id, 1),
        0,
        "ff_mov_cenc_init"
    );
    av_aes_ctr_set_iv(ctx.aes_ctr.as_mut().unwrap(), &track.senc[0].iv);

    let mut encrypted = Vec::with_capacity(plain.len());
    for (i, p) in plain.iter().enumerate() {
        if i > 0 {
            assert_eq!(
                &av_aes_ctr_get_iv(ctx.aes_ctr.as_ref().unwrap())[..8],
                &track.senc[i].iv,
                "sample {i}: IV sequence"
            );
        }
        let mut pb =
            AVIOContext::ffio_init_write_context(vec![0; p.len() + 64], (p.len() + 64) as i32);
        match codec_id {
            AV_CODEC_ID_AAC => {
                assert_eq!(ff_mov_cenc_write_packet(&mut ctx, &mut pb, p), 0);
            }
            AV_CODEC_ID_H264 => {
                let avcc = avcc.expect("avcC");
                let nal_length_size = (avcc[4] & 0x3) as i32 + 1;
                assert_eq!(
                    ff_mov_cenc_avc_write_nal_units(&mut ctx, nal_length_size, &mut pb, p),
                    0
                );
            }
            AV_CODEC_ID_AV1 => {
                let pkt = AVPacket::new(p);
                assert_eq!(
                    ff_mov_cenc_av1_write_obus(&mut ctx, &mut pb, &pkt),
                    track.samples[i].len() as i32
                );
            }
            other => panic!("unhandled codec {other}"),
        }
        encrypted.push(pb.buffer[..pb.buf_ptr].to_vec());
    }

    for (i, e) in track.samples.iter().enumerate() {
        assert_eq!(&encrypted[i], e, "sample {i}: ciphertext");
    }

    // Auxiliary info == the senc payload, sizes == saiz.
    assert_eq!(ctx.auxiliary_info_entries as usize, track.senc.len());
    let mut aux = Vec::new();
    for e in &track.senc {
        aux.extend_from_slice(&e.raw);
    }
    assert_eq!(
        &ctx.auxiliary_info[..ctx.auxiliary_info_size],
        aux.as_slice()
    );
    if use_subsamples != 0 {
        assert_eq!(
            &ctx.auxiliary_info_sizes[..track.senc.len()],
            track.saiz.as_slice()
        );
    } else {
        assert!(track.saiz.iter().all(|&s| s == 8), "saiz default size");
    }

    // The senc TLV points at the senc payload inside the file.
    assert_eq!(track.saio, vec![(track.senc_offset + 16) as u64]);

    // Byte-identical senc/saio/saiz at their original file offset.
    let mut pb = AVIOContext::ffio_init_write_context(
        vec![0; track.senc_offset + track.senc_box_len + 1024],
        (track.senc_offset + track.senc_box_len + 1024) as i32,
    );
    pb.avio_write(&vec![0u8; track.senc_offset]);
    ff_mov_cenc_write_stbl_atoms(&mut ctx, &mut pb, 0);
    // senc + saio + saiz are contiguous after stco.
    let written = &pb.buffer[track.senc_offset..pb.buf_ptr];
    assert_eq!(
        written,
        &enc[track.senc_offset..track.senc_offset + written.len()],
        "senc/saio/saiz bytes"
    );

    // Byte-identical sinf.
    if !track.sinf.is_empty() {
        let frma = boxes(&track.sinf, 8, track.sinf.len())
            .into_iter()
            .find(|b| &b.typ == b"frma")
            .expect("frma");
        // MOV tag values are little-endian packed fourccs (MKTAG).
        let tag = u32::from_le_bytes(
            track.sinf[frma.payload..frma.payload + 4]
                .try_into()
                .unwrap(),
        );
        let mut pb = AVIOContext::ffio_init_write_context(vec![0; 1024], 1024);
        assert!(ff_mov_cenc_write_sinf_tag(tag, &mut pb, &KID) > 0);
        assert_eq!(&pb.buffer[..pb.buf_ptr], track.sinf.as_slice(), "sinf");
    }
}

// ---------------------------------------------------------------------------
// AAC (whole-packet encryption, no subsamples)
// ---------------------------------------------------------------------------

#[test]
fn movenccenc_aac_oracle() {
    let plain = fixture("aac_plain.m4a");
    let enc = fixture("aac_cenc.m4a");
    let pt = mp4_tracks(&plain);
    let et = mp4_tracks(&enc);
    assert_eq!(pt.len(), 1);
    assert_eq!(et.len(), 1);
    assert_eq!(&pt[0].handler, b"soun");
    assert_eq!(pt[0].sizes, et[0].sizes);
    check_track(&enc, &et[0], &pt[0].samples, AV_CODEC_ID_AAC, 0, None);
}

// ---------------------------------------------------------------------------
// H.264 (subsamples, length-prefixed NAL units)
// ---------------------------------------------------------------------------

#[test]
fn movenccenc_h264_oracle() {
    let plain = fixture("h264_plain.mp4");
    let enc = fixture("h264_cenc.mp4");
    let pt = mp4_tracks(&plain);
    let et = mp4_tracks(&enc);
    assert_eq!(pt.len(), 1);
    assert_eq!(et.len(), 1);
    assert_eq!(&pt[0].handler, b"vide");
    assert_eq!(pt[0].sizes, et[0].sizes);

    // avcC of the plain file.
    let avcc = avcc_of(&plain);

    check_track(
        &enc,
        &et[0],
        &pt[0].samples,
        AV_CODEC_ID_H264,
        1,
        Some(&avcc),
    );
}

/// The Annex B NAL parser produces the same clear/encrypted split as the
/// length-prefixed path for the same NAL units (x264 uses 4-byte lengths).
#[test]
fn movenccenc_h264_annexb_matches_length_prefixed() {
    let plain = fixture("h264_plain.mp4");
    let enc = fixture("h264_cenc.mp4");
    let pt = mp4_tracks(&plain);
    let et = mp4_tracks(&enc);
    let avcc = avcc_of(&plain);
    let nal_length_size = (avcc[4] & 0x3) as usize + 1;
    assert_eq!(nal_length_size, 4, "x264 length prefix");

    for (i, p) in pt[0].samples.iter().enumerate() {
        // Convert the length-prefixed sample to Annex B.
        let mut annexb = Vec::new();
        let mut q = 0usize;
        while q + nal_length_size <= p.len() {
            let mut n = 0usize;
            for j in 0..nal_length_size {
                n = (n << 8) | p[q + j] as usize;
            }
            q += nal_length_size;
            annexb.extend_from_slice(&[0, 0, 0, 1]);
            annexb.extend_from_slice(&p[q..q + n]);
            q += n;
        }
        assert_eq!(q, p.len(), "sample {i}: complete NAL walk");

        let mut ctx_len = MovMuxCencContext::default();
        let mut ctx_annexb = MovMuxCencContext::default();
        assert_eq!(
            ff_mov_cenc_init(&mut ctx_len, &KEY, 1, AV_CODEC_ID_H264, 1),
            0
        );
        assert_eq!(
            ff_mov_cenc_init(&mut ctx_annexb, &KEY, 1, AV_CODEC_ID_H264, 1),
            0
        );
        av_aes_ctr_set_iv(ctx_len.aes_ctr.as_mut().unwrap(), &et[0].senc[i].iv);
        av_aes_ctr_set_iv(ctx_annexb.aes_ctr.as_mut().unwrap(), &et[0].senc[i].iv);

        let mut pb_len = AVIOContext::ffio_init_write_context(
            vec![0; p.len() * 2 + 64],
            (p.len() * 2 + 64) as i32,
        );
        let mut pb_annexb = AVIOContext::ffio_init_write_context(
            vec![0; annexb.len() * 2 + 64],
            (annexb.len() * 2 + 64) as i32,
        );

        assert_eq!(
            ff_mov_cenc_avc_write_nal_units(&mut ctx_len, nal_length_size as i32, &mut pb_len, p),
            0
        );
        let ret = ff_mov_cenc_avc_parse_nal_units(&mut ctx_annexb, &mut pb_annexb, &annexb);
        assert!(ret > 0);
        assert_eq!(ret as usize, pb_annexb.buf_ptr);

        assert_eq!(
            &pb_annexb.buffer[..pb_annexb.buf_ptr],
            &pb_len.buffer[..pb_len.buf_ptr],
            "sample {i}: annex B and length-prefixed encryption agree"
        );
        assert_eq!(
            ctx_annexb.auxiliary_info_size, ctx_len.auxiliary_info_size,
            "sample {i}: same auxiliary info size"
        );
        assert_eq!(
            &ctx_annexb.auxiliary_info[..ctx_annexb.auxiliary_info_size],
            &ctx_len.auxiliary_info[..ctx_len.auxiliary_info_size],
            "sample {i}: same subsample table"
        );
    }
}

// ---------------------------------------------------------------------------
// AV1 (OBU path)
// ---------------------------------------------------------------------------

fn ivf_frames(data: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&data[..4], b"DKIF");
    let header_len = u16::from_le_bytes([data[6], data[7]]) as usize;
    let mut p = header_len;
    let mut out = Vec::new();
    while p + 12 <= data.len() {
        let sz = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        p += 12;
        out.push(data[p..p + sz].to_vec());
        p += sz;
    }
    out
}

#[test]
fn movenccenc_av1_oracle() {
    let ivf = fixture("av1.ivf");
    let enc = fixture("av1_cenc.mp4");
    let frames = ivf_frames(&ivf);
    let et = mp4_tracks(&enc);
    assert_eq!(et.len(), 1);
    assert_eq!(&et[0].handler, b"vide");
    assert_eq!(frames.len(), et[0].samples.len(), "IVF frames = samples");
    check_track(&enc, &et[0], &frames, AV_CODEC_ID_AV1, 1, None);
}

// ---------------------------------------------------------------------------
// nal.c helper
// ---------------------------------------------------------------------------

#[test]
fn movenccenc_nal_find_startcode() {
    let data = [0u8, 0, 0, 1, 0x67, 0xAA, 0, 0, 1, 0x68, 0, 0, 0, 1, 0x65];
    assert_eq!(ff_nal_find_startcode(&data, 0, data.len()), 0);
    assert_eq!(ff_nal_find_startcode(&data, 5, data.len()), 6);
    // The start code at 11 is preceded by a zero byte, which is included.
    assert_eq!(ff_nal_find_startcode(&data, 10, data.len()), 10);
    assert_eq!(ff_nal_find_startcode(&data, 14, data.len()), data.len());
    // No start code: returns end.
    assert_eq!(ff_nal_find_startcode(&[1, 2, 3, 4], 0, 4), 4);
}

// ---------------------------------------------------------------------------
// movenc_ttml.c
//
// The TTML muxer (`ttmlenc.c`) is a separate PENDING entry, so it is a mock
// boundary here: the tests check the ported queue/range logic of movenc_ttml.c
// itself, not the XML rendering.
// ---------------------------------------------------------------------------

/// Records the packets handed to `av_write_frame()` and mirrors them into the
/// dynamic buffer (so the generated TTML packet data is inspectable).
struct MockTtml {
    pb: Option<AVIOContext<DynBuffer>>,
    frames: Vec<(i64, i64, i64, i32)>,
    header_calls: i32,
    trailer_calls: i32,
}

impl MockTtml {
    fn new() -> Self {
        Self {
            pb: Some(avio_open_dyn_buf()),
            frames: Vec::new(),
            header_calls: 0,
            trailer_calls: 0,
        }
    }
}

impl TtmlMuxer for MockTtml {
    fn pb(&mut self) -> &mut AVIOContext<DynBuffer> {
        self.pb.as_mut().unwrap()
    }
    fn stream_time_base(&mut self) -> AVRational {
        AVRational::new(1, 1000)
    }
    fn write_header(&mut self) -> i32 {
        self.header_calls += 1;
        0
    }
    fn write_frame(&mut self, pkt: &AVPacket) -> i32 {
        self.frames
            .push((pkt.pts, pkt.dts, pkt.duration, pkt.stream_index));
        let rec = format!(
            "pts={} dts={} dur={} idx={};",
            pkt.pts, pkt.dts, pkt.duration, pkt.stream_index
        );
        self.pb().avio_write(rec.as_bytes());
        0
    }
    fn write_trailer(&mut self) -> i32 {
        self.trailer_calls += 1;
        0
    }
    fn take_output(&mut self) -> Vec<u8> {
        let pb = self.pb.take().unwrap();
        let (len, mut buf) = avio_close_dyn_buf(pb);
        // The C caller uses the returned size (`av_packet_from_data(pkt, buf,
        // buf_len)`), not the padded allocation.
        buf.truncate(len.max(0) as usize);
        buf
    }
    fn discard_output(&mut self) {
        ffio_free_dyn_buf(&mut self.pb);
    }
}

fn pkt(pts: i64, duration: i64) -> AVPacket {
    let mut p = AVPacket::new(b"subtitle");
    p.pts = pts;
    p.dts = pts;
    p.duration = duration;
    p
}

fn ttml_track() -> TtmlTrack {
    TtmlTrack {
        time_base: AVRational::new(1, 1000),
        start_dts: 0,
        ..Default::default()
    }
}

fn open_mock(_par: &AVCodecParameters, _tb: AVRational) -> Result<Box<dyn TtmlMuxer>, i32> {
    Ok(Box::new(MockTtml::new()))
}

#[test]
fn movenc_ttml_time_limited_squash() {
    let mut track = ttml_track();
    for (pts, dur) in [(0, 50), (50, 100), (150, 100), (250, 10)] {
        assert_eq!(
            track.squashed_packet_queue.put_move(pkt(pts, dur), false),
            0
        );
    }
    let mut ttml = MockTtml::new();
    let mut p = AVPacket::default();
    let (mut start, mut dur) = (100i64, 100i64);

    assert_eq!(
        mov_write_ttml_document_from_queue(&mut track, &mut ttml, &mut p, &mut start, &mut dur),
        0
    );
    assert_eq!(
        ttml.frames,
        // The first packet's pts is clamped to start_ts but its dts is NOT
        // adjusted (the C code only rewrites pts).
        vec![(100, 50, 50, 0), (150, 150, 50, 0)],
        "clamped and split packets"
    );
    assert_eq!((start, dur), (100, 100));

    // The overflowing tail was re-queued before the out-of-range packet.
    let mut left: Vec<(i64, i64)> = Vec::new();
    while let Some(p) = track.squashed_packet_queue.get() {
        left.push((p.pts, p.duration));
    }
    assert_eq!(left, vec![(200, 50), (250, 10)]);
}

#[test]
fn movenc_ttml_dfxp_offsets_pts() {
    let mut track = ttml_track();
    track.codec_tag = MOV_ISMV_TTML_TAG;
    track.squashed_packet_queue.put_move(pkt(120, 30), false);
    let mut ttml = MockTtml::new();
    let mut p = AVPacket::default();
    let (mut start, mut dur) = (100i64, 100i64);

    assert_eq!(
        mov_write_ttml_document_from_queue(&mut track, &mut ttml, &mut p, &mut start, &mut dur),
        0
    );
    assert_eq!(ttml.frames, vec![(20, 20, 30, 0)]);
}

#[test]
fn movenc_ttml_unlimited_document() {
    let mut track = ttml_track();
    track.track_duration = 100; // start_ts = start_dts + track_duration
    track.squashed_packet_queue.put_move(pkt(0, 50), false);
    track.squashed_packet_queue.put_move(pkt(100, 200), false);
    let mut ttml = MockTtml::new();
    let mut p = AVPacket::default();
    let (mut start, mut dur) = (AV_NOPTS_VALUE, 0i64);

    assert_eq!(
        mov_write_ttml_document_from_queue(&mut track, &mut ttml, &mut p, &mut start, &mut dur),
        0
    );
    assert_eq!(ttml.frames, vec![(0, 0, 50, 0), (100, 100, 200, 0)]);
    assert_eq!((start, dur), (100, 200));
}

#[test]
fn movenc_ttml_calculate_start_end_of_other_tracks() {
    let subtitle = TtmlTrack {
        time_base: AVRational::new(1, 1000),
        end_pts: 100,
        entry: 1,
        ..Default::default()
    };
    let video = TtmlTrack {
        time_base: AVRational::new(1, 90000),
        start_dts: 0,
        entry: 1,
        cluster_dts: 9000,
        cluster_cts: 450,
        end_pts: 180000,
        ..Default::default()
    };
    let mut mov = MovMuxState {
        tracks: vec![subtitle, video],
        flags: 0,
    };

    let (mut start, mut end) = (0i64, 0i64);
    mov_calculate_start_and_end_of_other_tracks(&mov, 0, &mut start, &mut end);
    // picked_start = rescale(9450, 1/90000 -> 1/1000) = 105,
    // picked_end = rescale(180000) = 2000.
    assert_eq!((start, end), (100, 2000));

    // NOPTS start is replaced by the picked start.
    mov.tracks[0].end_pts = AV_NOPTS_VALUE;
    let (mut start, mut end) = (0i64, 0i64);
    mov_calculate_start_and_end_of_other_tracks(&mov, 0, &mut start, &mut end);
    assert_eq!((start, end), (105, 2000));

    // Squashed / not started / empty tracks are skipped.
    mov.tracks[1].squash_fragment_samples_to_one = true;
    mov.tracks[1].start_dts = AV_NOPTS_VALUE;
    mov.tracks[0].end_pts = 100;
    let (mut start, mut end) = (0i64, 0i64);
    mov_calculate_start_and_end_of_other_tracks(&mov, 0, &mut start, &mut end);
    assert_eq!((start, end), (100, 100));
}

#[test]
fn movenc_ttml_generate_empty_document() {
    // Fragmented: the start/end of other tracks resolves the range.
    let mut mov = MovMuxState {
        tracks: vec![TtmlTrack {
            end_pts: 100,
            ..ttml_track()
        }],
        flags: 2, // FF_MOV_FLAG_FRAGMENT
    };
    let mut p = AVPacket::default();
    assert_eq!(
        ff_mov_generate_squashed_ttml_packet(&mut mov, 0, &mut p, &mut open_mock),
        0
    );
    assert_eq!(p.data(), EMPTY_TTML_DOCUMENT);
    assert_eq!(p.pts, 100);
    assert_eq!(p.dts, 100);
    assert_eq!(p.duration, 0);
    assert_ne!(p.flags & 1, 0, "AV_PKT_FLAG_KEY");

    // Not fragmented: no range, so NOPTS becomes zero.
    let mut mov = MovMuxState {
        tracks: vec![ttml_track()],
        flags: 0,
    };
    let mut p = AVPacket::default();
    assert_eq!(
        ff_mov_generate_squashed_ttml_packet(&mut mov, 0, &mut p, &mut open_mock),
        0
    );
    assert_eq!(p.data(), EMPTY_TTML_DOCUMENT);
    assert_eq!((p.pts, p.dts, p.duration), (0, 0, 0));
}

#[test]
fn movenc_ttml_generate_from_queue() {
    let mut track = ttml_track();
    track.end_pts = 100;
    track.squashed_packet_queue.put_move(pkt(100, 50), false);
    let mut mov = MovMuxState {
        tracks: vec![
            track,
            TtmlTrack {
                time_base: AVRational::new(1, 90000),
                start_dts: 0,
                entry: 1,
                cluster_dts: 0,
                cluster_cts: 0,
                end_pts: 180000,
                ..Default::default()
            },
        ],
        flags: 2,
    };
    let mut p = AVPacket::default();
    assert_eq!(
        ff_mov_generate_squashed_ttml_packet(&mut mov, 0, &mut p, &mut open_mock),
        0
    );
    // Range [100, 2000): the queued packet is written at its own pts.
    assert_eq!(p.data(), b"pts=100 dts=100 dur=50 idx=0;");
    assert_eq!((p.pts, p.dts, p.duration), (100, 100, 1900));
}
