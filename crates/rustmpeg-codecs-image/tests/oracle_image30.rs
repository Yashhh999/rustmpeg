use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DPX, AV_CODEC_ID_PBM, AV_CODEC_ID_PGM, AV_CODEC_ID_PPM, AV_CODEC_ID_QOI,
    AV_CODEC_ID_RADIANCE_HDR, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_image::dpx::{DpxDecoder, DpxEncoder};
use rustmpeg_codecs_image::hdr::HdrEncoder;
use rustmpeg_codecs_image::jpegxl_parse::{
    ff_jpegxl_collect_codestream_header, ff_jpegxl_parse_codestream_header, JxlMetadata,
};
use rustmpeg_codecs_image::png::{decode_png, encode_png};
use rustmpeg_codecs_image::pnm::{PnmDecoder, PnmEncoder};
use rustmpeg_codecs_image::proresenc_kostya::{ProresKostyaEncoder, ProresKostyaOptions};
use rustmpeg_codecs_image::proresenc_kostya_common::{PRORES_PROFILE_4444, PRORES_PROFILE_STANDARD};
use rustmpeg_codecs_image::qoi::QoiEncoder;
use rustmpeg_util::pkt_flag;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF};

fn make_frame(fmt: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = fmt;
    f.width = w;
    f.height = h;
    f.pts = 0;
    f.pkt_duration = 1;
    f.time_base = AVRational::new(1, 25);
    match fmt {
        AV_PIX_FMT_RGB24 | AV_PIX_FMT_RGBA | AV_PIX_FMT_BGR24 | AV_PIX_FMT_GRAY8 => {
            let bpp = match fmt {
                AV_PIX_FMT_GRAY8 => 1,
                AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => 3,
                _ => 4,
            };
            let stride = w as usize * bpp;
            f.linesize[0] = stride as i32;
            f.buf[0] = Some(AVBuffer::from_bytes(raw));
            assert_eq!(raw.len(), stride * h as usize);
        }
        AV_PIX_FMT_YUV422P10LE => {
            let w = w as usize;
            let h = h as usize;
            let y = w * h * 2;
            let c = (w / 2) * h * 2;
            f.linesize[0] = (w * 2) as i32;
            f.linesize[1] = (w) as i32;
            f.linesize[2] = (w) as i32;
            f.buf[0] = Some(AVBuffer::from_bytes(&raw[0..y]));
            f.buf[1] = Some(AVBuffer::from_bytes(&raw[y..y + c]));
            f.buf[2] = Some(AVBuffer::from_bytes(&raw[y + c..y + c + c]));
        }
        AV_PIX_FMT_YUV444P10LE => {
            let w = w as usize;
            let h = h as usize;
            let plane = w * h * 2;
            f.linesize[0] = (w * 2) as i32;
            f.linesize[1] = (w * 2) as i32;
            f.linesize[2] = (w * 2) as i32;
            f.buf[0] = Some(AVBuffer::from_bytes(&raw[0..plane]));
            f.buf[1] = Some(AVBuffer::from_bytes(&raw[plane..plane * 2]));
            f.buf[2] = Some(AVBuffer::from_bytes(&raw[plane * 2..plane * 3]));
        }
        175 /* AV_PIX_FMT_GBRPF32 */ => {
            let w = w as usize;
            let h = h as usize;
            let plane = w * h * 4;
            f.linesize[0] = (w * 4) as i32;
            f.linesize[1] = (w * 4) as i32;
            f.linesize[2] = (w * 4) as i32;
            f.buf[0] = Some(AVBuffer::from_bytes(&raw[0..plane]));
            f.buf[1] = Some(AVBuffer::from_bytes(&raw[plane..plane * 2]));
            f.buf[2] = Some(AVBuffer::from_bytes(&raw[plane * 2..plane * 3]));
        }
        _ => panic!("unsupported fmt {fmt}"),
    }
    f
}

fn encode_one(enc: &mut dyn Encoder, frame: &AVFrame) -> AVPacket {
    enc.send_frame(Some(frame)).unwrap();
    let pkt = enc.receive_packet().unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    pkt
}

fn decode_one(dec: &mut dyn Decoder, data: &[u8]) -> AVFrame {
    dec.send_packet(Some(&AVPacket::new(data))).unwrap();
    dec.receive_frame().unwrap()
}

#[test]
fn png_decode_ffmpeg_rgb24() {
    let f = decode_png(include_bytes!("image30/rgb24_32x24.png")).unwrap();
    assert_eq!((f.width, f.height, f.format), (32, 24, AV_PIX_FMT_RGB24));
    assert_eq!(f.plane(0), &include_bytes!("image30/rgb24_32x24.raw")[..]);
}

#[test]
fn png_decode_ffmpeg_rgba() {
    let f = decode_png(include_bytes!("image30/rgba_32x24.png")).unwrap();
    assert_eq!((f.width, f.height, f.format), (32, 24, AV_PIX_FMT_RGBA));
    assert_eq!(f.plane(0), &include_bytes!("image30/rgba_32x24.raw")[..]);
}

#[test]
fn png_decode_ffmpeg_gray() {
    let f = decode_png(include_bytes!("image30/gray_32x24.png")).unwrap();
    assert_eq!((f.width, f.height, f.format), (32, 24, AV_PIX_FMT_GRAY8));
    assert_eq!(f.plane(0), &include_bytes!("image30/gray_32x24.raw")[..]);
}

#[test]
fn png_decode_ffmpeg_odd_rgb24() {
    let f = decode_png(include_bytes!("image30/rgb24_odd_33x23.png")).unwrap();
    assert_eq!((f.width, f.height, f.format), (33, 23, AV_PIX_FMT_RGB24));
    assert_eq!(f.plane(0), &include_bytes!("image30/rgb24_odd_33x23.raw")[..]);
}

#[test]
fn png_decode_ffmpeg_rgb48() {
    let f = decode_png(include_bytes!("image30/rgb48_16x8.png")).unwrap();
    assert_eq!((f.width, f.height, f.format), (16, 8, AV_PIX_FMT_RGB48BE));
    assert_eq!(f.plane(0), &include_bytes!("image30/rgb48_16x8.raw")[..]);
}

#[test]
fn png_encode_roundtrip_rgb24_rgba_gray() {
    let cases: [(i32, i32, i32, &[u8]); 3] = [
        (AV_PIX_FMT_RGB24, 32, 24, include_bytes!("image30/rgb24_32x24.raw")),
        (AV_PIX_FMT_RGBA, 32, 24, include_bytes!("image30/rgba_32x24.raw")),
        (AV_PIX_FMT_GRAY8, 32, 24, include_bytes!("image30/gray_32x24.raw")),
    ];
    for (fmt, w, h, raw) in cases {
        let mut frame = make_frame(fmt, w, h, raw);
        frame.pts = 7;
        frame.pkt_duration = 1;
        frame.time_base = AVRational::new(1, 25);
        let png = encode_png(&frame).unwrap();
        let back = decode_png(&png).unwrap();
        assert_eq!(back.format, fmt);
        assert_eq!((back.width, back.height), (w, h));
        assert_eq!(back.plane(0), raw, "png roundtrip fmt={fmt}");
    }
}

#[test]
fn qoi_encode_bitexact_ffmpeg() {
    // ffmpeg 9.1 qoi encoder reference packets.
    let mut enc = QoiEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_QOI);
    par.width = 32;
    par.height = 24;
    par.format = AV_PIX_FMT_RGB24;
    par.color_trc = 2; // unspecified, matches ffmpeg default
    enc.open(&par).unwrap();
    let pkt = encode_one(
        &mut enc,
        &make_frame(AV_PIX_FMT_RGB24, 32, 24, include_bytes!("image30/rgb24_32x24.raw")),
    );
    assert_eq!(
        pkt.data(),
        &include_bytes!("image30/rgb24_32x24.qoi")[..],
        "qoi rgb24 packet mismatch"
    );
    assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);

    let mut enc2 = QoiEncoder::new();
    let mut par2 = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_QOI);
    par2.width = 32;
    par2.height = 24;
    par2.format = AV_PIX_FMT_RGBA;
    par2.color_trc = 2;
    enc2.open(&par2).unwrap();
    let pkt2 = encode_one(
        &mut enc2,
        &make_frame(AV_PIX_FMT_RGBA, 32, 24, include_bytes!("image30/rgba_32x24.raw")),
    );
    assert_eq!(
        pkt2.data(),
        &include_bytes!("image30/rgba_32x24.qoi")[..],
        "qoi rgba packet mismatch"
    );
}

#[test]
fn hdr_encode_bitexact_ffmpeg() {
    let mut enc = HdrEncoder::new();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RADIANCE_HDR);
    par.width = 16;
    par.height = 8;
    par.format = 175; // AV_PIX_FMT_GBRPF32
    par.sample_aspect_ratio = AVRational::new(0, 1);
    enc.open(&par).unwrap();
    let pkt = encode_one(
        &mut enc,
        &make_frame(175, 16, 8, include_bytes!("image30/gbrpf32_16x8.raw")),
    );
    assert_eq!(
        pkt.data(),
        &include_bytes!("image30/gbrpf32_16x8.hdr")[..],
        "hdr packet mismatch"
    );
}

#[test]
fn dpx_decode_ffmpeg_rgb24() {
    let mut dec = DpxDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DPX))
        .unwrap();
    let f = decode_one(&mut dec, include_bytes!("image30/rgb24_32x24.dpx"));
    assert_eq!((f.width, f.height, f.format), (32, 24, AV_PIX_FMT_RGB24));
    assert_eq!(f.plane(0), &include_bytes!("image30/rgb24_32x24.raw")[..]);
}

#[test]
fn dpx_decode_ffmpeg_odd_rgb24() {
    let mut dec = DpxDecoder::new();
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_DPX))
        .unwrap();
    let f = decode_one(&mut dec, include_bytes!("image30/rgb24_odd_33x23.dpx"));
    assert_eq!((f.width, f.height, f.format), (33, 23, AV_PIX_FMT_RGB24));
    assert_eq!(f.plane(0), &include_bytes!("image30/rgb24_odd_33x23.raw")[..]);
}

#[test]
fn pnm_decode_ffmpeg_ppm_pgm_pbm() {
    let mut dec = PnmDecoder::new(AV_CODEC_ID_PPM);
    dec.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PPM))
        .unwrap();
    let f = decode_one(&mut dec, include_bytes!("image30/rgb24_32x24.ppm"));
    assert_eq!((f.width, f.height, f.format), (32, 24, AV_PIX_FMT_RGB24));
    assert_eq!(f.plane(0), &include_bytes!("image30/rgb24_32x24.raw")[..]);

    let mut dec2 = PnmDecoder::new(AV_CODEC_ID_PGM);
    dec2.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PGM))
        .unwrap();
    let f2 = decode_one(&mut dec2, include_bytes!("image30/gray_32x24.pgm"));
    assert_eq!((f2.width, f2.height, f2.format), (32, 24, AV_PIX_FMT_GRAY8));
    assert_eq!(f2.plane(0), &include_bytes!("image30/gray_32x24.raw")[..]);

    let mut dec3 = PnmDecoder::new(AV_CODEC_ID_PBM);
    dec3.open(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PBM))
        .unwrap();
    let f3 = decode_one(&mut dec3, include_bytes!("image30/gray_32x24.pbm"));
    assert_eq!((f3.width, f3.height), (32, 24));
    assert!(!f3.plane(0).is_empty());
}

#[test]
fn pnm_encode_bitexact_ffmpeg() {
    // PPM
    let mut enc = PnmEncoder::new(AV_CODEC_ID_PPM);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PPM);
    par.width = 32;
    par.height = 24;
    par.format = AV_PIX_FMT_RGB24;
    enc.open(&par).unwrap();
    let pkt = encode_one(
        &mut enc,
        &make_frame(AV_PIX_FMT_RGB24, 32, 24, include_bytes!("image30/rgb24_32x24.raw")),
    );
    assert_eq!(
        pkt.data(),
        &include_bytes!("image30/rgb24_32x24.ppm")[..],
        "ppm packet mismatch"
    );

    // PGM
    let mut enc2 = PnmEncoder::new(AV_CODEC_ID_PGM);
    let mut par2 = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PGM);
    par2.width = 32;
    par2.height = 24;
    par2.format = AV_PIX_FMT_GRAY8;
    enc2.open(&par2).unwrap();
    let pkt2 = encode_one(
        &mut enc2,
        &make_frame(AV_PIX_FMT_GRAY8, 32, 24, include_bytes!("image30/gray_32x24.raw")),
    );
    assert_eq!(
        pkt2.data(),
        &include_bytes!("image30/gray_32x24.pgm")[..],
        "pgm packet mismatch"
    );
}

#[test]
fn prores_ks_encode_bitexact_ffmpeg() {
    let yuv422 = include_bytes!("image30/yuv422p10_32x24.raw");
    let ref422 = include_bytes!("image30/yuv422p10_32x24.prores.bin");
    let mut opts = ProresKostyaOptions::default();
    opts.profile = PRORES_PROFILE_STANDARD; // ffmpeg -profile:v 2
    let mut enc = ProresKostyaEncoder::with_options(opts);
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 0);
    par.width = 32;
    par.height = 24;
    par.format = AV_PIX_FMT_YUV422P10LE;
    enc.open(&par).unwrap();
    let pkt = encode_one(&mut enc, &make_frame(AV_PIX_FMT_YUV422P10LE, 32, 24, yuv422));
    assert_eq!(pkt.data(), &ref422[..], "prores 422 standard packet mismatch");

    let yuv444 = include_bytes!("image30/yuv444p10_32x24.raw");
    let ref444 = include_bytes!("image30/yuv444p10_32x24.prores.bin");
    let mut opts2 = ProresKostyaOptions::default();
    opts2.profile = PRORES_PROFILE_4444;
    let mut enc2 = ProresKostyaEncoder::with_options(opts2);
    let mut par2 = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 0);
    par2.width = 32;
    par2.height = 24;
    par2.format = AV_PIX_FMT_YUV444P10LE;
    enc2.open(&par2).unwrap();
    let pkt2 = encode_one(&mut enc2, &make_frame(AV_PIX_FMT_YUV444P10LE, 32, 24, yuv444));
    assert_eq!(pkt2.data(), &ref444[..], "prores 4444 packet mismatch");
}

#[test]
fn jpegxl_parse_ffmpeg_header() {
    let data = include_bytes!("image30/rgb24_32x24.jxl");
    // Collect codestream from container/box if needed; ffmpeg libjxl may emit bare codestream or container.
    let mut buf = vec![0u8; data.len() + 4096];
    let mut copied: i32 = 0;
    let codestream = match ff_jpegxl_collect_codestream_header(data, &mut buf, &mut copied) {
        Ok(_) if copied > 0 => buf[..copied as usize].to_vec(),
        _ => data.to_vec(),
    };
    let mut meta = JxlMetadata::default();
    ff_jpegxl_parse_codestream_header(&codestream, Some(&mut meta), 0).unwrap();
    assert_eq!((meta.width, meta.height), (32, 24));
}
