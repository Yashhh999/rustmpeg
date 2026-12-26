//! Oracle tests for the `dovi_rpu` bitstream filter in `rustmpeg-bsf`.
//!
//! Fixtures under `tests/fixtures/bsf11/` were produced at development time
//! with FFmpeg release/9.1 and are fully embedded here: the tests never invoke
//! ffmpeg.  The input is a real HEVC stream (libx265, 10-bit, BT.2020/PQ) with
//! Dolby Vision RPU NAL units (`UNSPEC62`) injected after every slice, crafted
//! from the `ff_dovi_rpu_parse` syntax of the C sources; the reference output
//! is the packet payloads produced by
//! `ffmpeg -i in.hevc -map 0:v -c copy -bsf:v dovi_rpu=<opts> -f data out.bin`.
//!
//! Fixture layout, per case `<name>`:
//! * `<name>.meta` - `opts=` filter options, `expect=` expected error
//!   (`0`, `INVALIDDATA` or `PATCHWELCOME`), `extradata=<hex>` (the Annex B
//!   extradata the demuxer handed to the bsf), then one `pkt=<size>:<flags>`
//!   line per input packet (flags as printed by ffprobe, `K__` = keyframe);
//! * `<name>.in.hex` - the concatenated input packet payloads;
//! * `<name>.out.hex` - the concatenated expected output packet payloads
//!   (empty when the filter is expected to fail).
//!
//! Compared byte-identically: every output packet payload.  The codec
//! parameters used for `init` are the ones the raw HEVC demuxer reports for
//! the fixture stream (32x32 yuv420p10le, BT.2020 NCL / BT.2020 / PQ, 25 fps),
//! so the internally generated `AVDOVIDecoderConfigurationRecord` is the same
//! one the C filter generated (asserted through `coded_side_data_out`).

use rustmpeg_bsf::dovi_rpu::{AV_DOVI_COMPRESSION_EXTENDED, DoviRpuBsf};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AV1, AV_CODEC_ID_HEVC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};
use rustmpeg_util::{AVPacket, AVRational};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/bsf11");

const AV_PKT_FLAG_KEY: i32 = 1;
const AV_PKT_FLAG_DISCARD: i32 = 4;

fn read_str(file: &str) -> String {
    std::fs::read_to_string(format!("{FIXTURES}/{file}"))
        .unwrap_or_else(|e| panic!("missing fixture {file}: {e}"))
}

fn hex_to_bytes(text: &str) -> Vec<u8> {
    let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(text.len() % 2 == 0, "odd hex length");
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn read_hex(file: &str) -> Vec<u8> {
    hex_to_bytes(&read_str(file))
}

struct Case {
    opts: String,
    expect: i32,
    extradata: Vec<u8>,
    coded_side_data: Vec<(i32, Vec<u8>)>,
    packets: Vec<(usize, i32)>,
    input: Vec<u8>,
    output: Vec<u8>,
}

fn load_case(name: &str) -> Case {
    let text = read_str(&format!("{name}.meta"));
    let mut c = Case {
        opts: String::new(),
        expect: 0,
        extradata: Vec::new(),
        coded_side_data: Vec::new(),
        packets: Vec::new(),
        input: read_hex(&format!("{name}.in.hex")),
        output: read_hex(&format!("{name}.out.hex")),
    };
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (k, v) = line.split_once('=').expect("key=value");
        match k {
            "opts" => c.opts = v.to_owned(),
            "expect" => {
                c.expect = match v {
                    "0" => 0,
                    "INVALIDDATA" => AVERROR_INVALIDDATA,
                    "PATCHWELCOME" => AVERROR_PATCHWELCOME,
                    other => panic!("unknown expect {other}"),
                }
            }
            "extradata" => c.extradata = hex_to_bytes(v),
            "sd" => {
                let (ty, hex) = v.split_once(':').unwrap();
                c.coded_side_data
                    .push((ty.parse().unwrap(), hex_to_bytes(hex)));
            }
            "pkt" => {
                let (size, flags) = v.split_once(':').unwrap();
                let mut f = 0;
                let chars: Vec<char> = flags.chars().collect();
                if chars.first() == Some(&'K') {
                    f |= AV_PKT_FLAG_KEY;
                }
                if chars.get(1) == Some(&'D') {
                    f |= AV_PKT_FLAG_DISCARD;
                }
                c.packets.push((size.parse().unwrap(), f));
            }
            other => panic!("unknown meta key {other}"),
        }
    }
    c
}

fn make_bsf(opts: &str) -> DoviRpuBsf {
    let mut bsf = DoviRpuBsf::new();
    for opt in opts.split(':').filter(|s| !s.is_empty()) {
        let (k, v) = opt.split_once('=').unwrap();
        bsf = match (k, v) {
            ("strip", "0") => bsf.strip(false),
            ("strip", "1") => bsf.strip(true),
            ("compression", "none") => bsf.compression(0),
            ("compression", "limited") => bsf.compression(1),
            ("compression", "extended") => bsf.compression(AV_DOVI_COMPRESSION_EXTENDED),
            other => panic!("unknown option {other:?}"),
        };
    }
    bsf
}

fn par_for(case: &Case, codec_id: i32) -> AVCodecParameters {
    // Values the raw HEVC / IVF demuxers report for the fixture streams.
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec_id);
    par.extradata.clone_from(&case.extradata);
    par.width = 32;
    par.height = 32;
    par.format = 62; // AV_PIX_FMT_YUV420P10LE
    par.color_space = 9; // AVCOL_SPC_BT2020_NCL
    par.color_primaries = 9; // AVCOL_PRI_BT2020
    par.color_trc = 16; // AVCOL_TRC_SMPTE2084
    par.framerate = AVRational::new(25, 1);
    par
}

fn assert_case(name: &str) {
    let case = load_case(name);
    let is_av1 = name.starts_with("av1_");
    let codec_id = if is_av1 { AV_CODEC_ID_AV1 } else { AV_CODEC_ID_HEVC };
    let expected_profile: u8 = if is_av1 { 10 } else { 8 };
    let mut bsf = make_bsf(&case.opts).coded_side_data(case.coded_side_data.clone());
    let par = par_for(&case, codec_id);

    if name == "repeat_ext" {
        // No DOVI_CONF: extended compression is rejected by the generated
        // configuration (strict compliance NORMAL); the CLI then produced no
        // output packets.
        assert_eq!(bsf.init(&par), Err(averror(22)), "{name}: init");
        return;
    }

    bsf.init(&par).unwrap_or_else(|e| panic!("{name}: init failed {e}"));

    if case.opts == "strip=1" {
        // DOVI_CONF is removed from par_out and no configuration is made.
        assert!(
            bsf.coded_side_data_out().is_empty(),
            "{name}: strip must drop DOVI_CONF"
        );
    } else if !case.coded_side_data.is_empty() {
        // The input DOVI_CONF is kept, with its compression field updated to
        // the filter option.
        assert_eq!(
            bsf.coded_side_data_out()[0],
            (29, vec![1, 0, 8, 1, 1, 0, 1, 1, 3]),
            "{name}: updated DOVI_CONF"
        );
    } else {
        // The generated configuration record must match the C one: profile 8,
        // level 1, rpu/bl present, compatibility id 1, requested compression.
        let sd = &bsf.coded_side_data_out()[0];
        assert_eq!(sd.0, 29, "{name}: DOVI_CONF side data type");
        assert_eq!(
            sd.1,
            vec![
                1,
                0,
                expected_profile,
                1,
                1,
                0,
                1,
                1,
                u8::try_from(match case.opts.as_str() {
                    "compression=none" => 0,
                    _ => 1,
                })
                .unwrap()
            ],
            "{name}: generated DOVI_CONF"
        );
    }

    let mut off = 0usize;
    let mut out = Vec::new();
    for (i, &(size, flags)) in case.packets.iter().enumerate() {
        let mut pkt = AVPacket::new(&case.input[off..off + size]);
        off += size;
        pkt.flags = flags;
        match bsf.filter(&pkt) {
            Ok(Some(pkt)) => out.extend_from_slice(pkt.data()),
            Ok(None) => {}
            Err(e) => {
                assert_eq!(e, case.expect, "{name}: packet {i} error");
                assert!(case.output.is_empty(), "{name}: unexpected early error");
                return;
            }
        }
    }
    assert_eq!(off, case.input.len(), "{name}: trailing input");
    assert_eq!(case.expect, 0, "{name}: expected an error");
    assert_eq!(out, case.output, "{name}: output payloads");
}

#[test]
fn bsf11_matches_oracle() {
    // Every fixture file is exercised at least once.
    for name in [
        "simple",
        "dm",
        "full",
        "float",
        "nonlq",
        "vdr1",
        "vary",
        "badtype",
        "noseq",
        "badnlq",
        "repeat_limited",
        "repeat_ext",
        "repeat_none",
        "strip",
        "av1_t35",
        "av1_repeat",
        "av1_strip",
        "av1_simple",
        "conf_ext",
    ] {
        assert_case(name);
    }
}

#[test]
fn jpegapp_oracle_matches_ffmpeg_9_1() {
    // Oracle: ffmpeg 9.1 (Gyan full_build), applied to embedded MJPEG input.
    //   ffmpeg -i in.mjpeg -c:v copy -bsf:v "jpegapp=sidecar=<hex>" -f mjpeg out.mjpeg
    // Input: 2 frames, testsrc 16x16 yuvj420p, mjpeg.
    use rustmpeg_bsf::JpegAppBsf;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    fn hex(s: &str) -> Vec<u8> {
        let t: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        (0..t.len() / 2)
            .map(|i| u8::from_str_radix(&t[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    let in_pkts: Vec<Vec<u8>> = vec![
        hex("ffd8ffe000104a46494600010200000100010000fffe00104c61766336332e32342e31303000ffdb0043000804040404040505050505050606060606060606060606060607070708080807070706060707080808080909090808080809090a0a0a0c0c0b0b0e0e0e111114ffc4006b000101010000000000000000000000000006030501010100000000000000000000000000000102100002020104000505010000000000000004030205011206071121001322143124412316151100020105010101010000000000000000010203050411061213152214ffc00011080010001003012200021100031100ffda000c03010002110311003f00332a8b5e3de2ba2283b0787636410f6932abca7a67049d21ca1150642286425014cd24463de32d9331ae70c473e5b6f9de23f0d6ec06c6aabc312ad250ff00e8001023422c0d9f15647c752e4346244544bd83fed5af2fcc72dd51ef19cab7176f6f0e34db6afe96ac1803575754e6fac33e30c84306345acfbb5617eb484974b967db99663aa5a7c63cb757b8f91afec6a11436c2e55a343542146e5dd6112f6ae284fd628d5e129784bbfc799a808f668f519353c20a6b6c0764c1f94d3b114ee3b5bb36cd5131a8b9c8844fe418e790e325a325c6c946d7eafc354e1fb22ee3bb0a2073e7b1ad0b377262d2768e37a27f1e2573188a02b8f0fcff00ffd9"),
        hex("ffd8ffe000104a46494600010200000100010000fffe00104c61766336332e32342e31303000ffdb0043000804040404040505050505050606060606060606060606060607070708080807070706060707080808080909090808080809090a0a0a0c0c0b0b0e0e0e111114ffc4006600010101000000000000000000000000000604050101010000000000000000000000000000010210000202020201040301000000000000000402030501061211070021142223411315110001040301010000000000000000000002010403050611131214ffc00011080010001003012200021100031100ffda000c03010002110311003f0032d516be3df15d1141d84e1d8d9043da3955e54f0ba42730e50912488b0488c8299c4855ef1995a4c7374c2e7d36de7711fc35b60363555e189570943ffa000408c8b20727c58c8f8f146c32a90b1133c83fe58e3ccf95ccbc97bc672f7a0f5db6d284ad0f66aa246a2a7acad5b01e61a780d6087105565fe65e523ccec1e7388f12c995cb657b6e3ef3eef59b27984a805975fb6d7a729e35961710a3a5171c477e5246c386dd718397db09ecddfebd4e4291d8d16137b8eea262d4afd6fce25f85c38234aee7d5ac8b0bb7ca028e768114dc5097d79434d98f18646f983575e25715eb7636496082d448923c8c68f46f7946eca303a4f89625956348a051d70d8fffd9"),
    ];

    // Case 1: insert APP1 before existing APP0 (pkt0), zero-length passthrough (pkt1).
    let sidecar1 = hex("00000008ffe100064142434400000000");
    let expected1: Vec<Vec<u8>> = vec![
        hex("ffd8ffe1000641424344ffe000104a46494600010200000100010000fffe00104c61766336332e32342e31303000ffdb0043000804040404040505050505050606060606060606060606060607070708080807070706060707080808080909090808080809090a0a0a0c0c0b0b0e0e0e111114ffc4006b000101010000000000000000000000000006030501010100000000000000000000000000000102100002020104000505010000000000000004030205011206071121001322143124412316151100020105010101010000000000000000010203050411061213152214ffc00011080010001003012200021100031100ffda000c03010002110311003f00332a8b5e3de2ba2283b0787636410f6932abca7a67049d21ca1150642286425014cd24463de32d9331ae70c473e5b6f9de23f0d6ec06c6aabc312ad250ff00e8001023422c0d9f15647c752e4346244544bd83fed5af2fcc72dd51ef19cab7176f6f0e34db6afe96ac1803575754e6fac33e30c84306345acfbb5617eb484974b967db99663aa5a7c63cb757b8f91afec6a11436c2e55a343542146e5dd6112f6ae284fd628d5e129784bbfc799a808f668f519353c20a6b6c0764c1f94d3b114ee3b5bb36cd5131a8b9c8844fe418e790e325a325c6c946d7eafc354e1fb22ee3bb0a2073e7b1ad0b377262d2768e37a27f1e2573188a02b8f0fcff00ffd9"),
        // pkt1 unchanged
        hex("ffd8ffe000104a46494600010200000100010000fffe00104c61766336332e32342e31303000ffdb0043000804040404040505050505050606060606060606060606060607070708080807070706060707080808080909090808080809090a0a0a0c0c0b0b0e0e0e111114ffc4006600010101000000000000000000000000000604050101010000000000000000000000000000010210000202020201040301000000000000000402030501061211070021142223411315110001040301010000000000000000000002010403050611131214ffc00011080010001003012200021100031100ffda000c03010002110311003f0032d516be3df15d1141d84e1d8d9043da3955e54f0ba42730e50912488b0488c8299c4855ef1995a4c7374c2e7d36de7711fc35b60363555e189570943ffa000408c8b20727c58c8f8f146c32a90b1133c83fe58e3ccf95ccbc97bc672f7a0f5db6d284ad0f66aa246a2a7acad5b01e61a780d6087105565fe65e523ccec1e7388f12c995cb657b6e3ef3eef59b27984a805975fb6d7a729e35961710a3a5171c477e5246c386dd718397db09ecddfebd4e4291d8d16137b8eea262d4afd6fce25f85c38234aee7d5ac8b0bb7ca028e768114dc5097d79434d98f18646f983575e25715eb7636496082d448923c8c68f46f7946eca303a4f89625956348a051d70d8fffd9"),
    ];

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_MJPEG);
    par.codec_id = AV_CODEC_ID_MJPEG;
    let mut bsf = JpegAppBsf::new(sidecar1);
    bsf.init(&par).unwrap();
    for (i, (inp, exp)) in in_pkts.iter().zip(expected1.iter()).enumerate() {
        let pkt = AVPacket::new(inp);
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), exp.as_slice(), "case1 packet {i} mismatch");
    }

    // Case 2: replace existing APP0 when payload starts with APP0 (pkt0), passthrough (pkt1).
    let sidecar2 = hex("00000006ffe00004010200000000");
    let expected2: Vec<Vec<u8>> = vec![
        hex("ffd8ffe000040102fffe00104c61766336332e32342e31303000ffdb0043000804040404040505050505050606060606060606060606060607070708080807070706060707080808080909090808080809090a0a0a0c0c0b0b0e0e0e111114ffc4006b000101010000000000000000000000000006030501010100000000000000000000000000000102100002020104000505010000000000000004030205011206071121001322143124412316151100020105010101010000000000000000010203050411061213152214ffc00011080010001003012200021100031100ffda000c03010002110311003f00332a8b5e3de2ba2283b0787636410f6932abca7a67049d21ca1150642286425014cd24463de32d9331ae70c473e5b6f9de23f0d6ec06c6aabc312ad250ff00e8001023422c0d9f15647c752e4346244544bd83fed5af2fcc72dd51ef19cab7176f6f0e34db6afe96ac1803575754e6fac33e30c84306345acfbb5617eb484974b967db99663aa5a7c63cb757b8f91afec6a11436c2e55a343542146e5dd6112f6ae284fd628d5e129784bbfc799a808f668f519353c20a6b6c0764c1f94d3b114ee3b5bb36cd5131a8b9c8844fe418e790e325a325c6c946d7eafc354e1fb22ee3bb0a2073e7b1ad0b377262d2768e37a27f1e2573188a02b8f0fcff00ffd9"),
        hex("ffd8ffe000104a46494600010200000100010000fffe00104c61766336332e32342e31303000ffdb0043000804040404040505050505050606060606060606060606060607070708080807070706060707080808080909090808080809090a0a0a0c0c0b0b0e0e0e111114ffc4006600010101000000000000000000000000000604050101010000000000000000000000000000010210000202020201040301000000000000000402030501061211070021142223411315110001040301010000000000000000000002010403050611131214ffc00011080010001003012200021100031100ffda000c03010002110311003f0032d516be3df15d1141d84e1d8d9043da3955e54f0ba42730e50912488b0488c8299c4855ef1995a4c7374c2e7d36de7711fc35b60363555e189570943ffa000408c8b20727c58c8f8f146c32a90b1133c83fe58e3ccf95ccbc97bc672f7a0f5db6d284ad0f66aa246a2a7acad5b01e61a780d6087105565fe65e523ccec1e7388f12c995cb657b6e3ef3eef59b27984a805975fb6d7a729e35961710a3a5171c477e5246c386dd718397db09ecddfebd4e4291d8d16137b8eea262d4afd6fce25f85c38234aee7d5ac8b0bb7ca028e768114dc5097d79434d98f18646f983575e25715eb7636496082d448923c8c68f46f7946eca303a4f89625956348a051d70d8fffd9"),
    ];

    let mut bsf2 = JpegAppBsf::new(sidecar2);
    bsf2.init(&par).unwrap();
    for (i, (inp, exp)) in in_pkts.iter().zip(expected2.iter()).enumerate() {
        let pkt = AVPacket::new(inp);
        let out = bsf2.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), exp.as_slice(), "case2 packet {i} mismatch");
    }
}
