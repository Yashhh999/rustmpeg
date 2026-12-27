//! Oracle tests for the video parser registry (`libavcodec/parsers.c`,
//! FFmpeg release/9.1) — `rustmpeg_codecs_video::parsers`.
//!
//! # What is under test
//!
//! `parsers.rs` is the video slice of FFmpeg's parser registry: the
//! `extern const FFCodecParser ff_*_parser` declarations, the
//! configure-generated `parser_list[]` array and `av_parser_iterate()`.
//! These tests check:
//!
//! 1. **Registry structure** — `C_PARSER_DECL_ORDER` (all 69 C externs),
//!    `parser_list()` (the 8 video descriptors, C declaration order),
//!    `av_parser_iterate()` cursor semantics, `video_parser_registry()` /
//!    `video_parser_init()` and the per-extern constructors.
//! 2. **End-to-end wiring** — every descriptor is driven through the real
//!    `av_parser_init` / `av_parser_parse2` framework (`rustmpeg-codec-core`)
//!    with an embedded hex fixture; the emitted packet `(size, pos, key)`
//!    list is compared against a table captured from the real FFmpeg 9.1
//!    `ffprobe`. The raw demuxers use the parser, so packet `size`/`pos` are
//!    exactly the parser's frame boundaries.
//! 3. **Chunk invariance** — the find_frame_end-based parsers are re-fed in
//!    chunk sizes 1/2/3/7/13/64/100/512/whole; the packet list must be
//!    identical for every chunking (the `ff_combine_frame` overread path).
//! 4. **Live ffprobe 9.1 oracle** (skipped when no non-rustmpeg `ffprobe` is
//!    on `PATH`): the same fixtures are re-checked against the system tools.
//!
//! # Fixtures (all embedded as hex, generated with system FFmpeg 9.1)
//!
//! * `mpeg1` — crafted MPEG-1 elementary stream (SEQ + I + P + SEQ_END),
//!   demuxed with `ffprobe -f mpegvideo`.
//! * `mpeg4` — `testsrc` 64x48 25fps, 3 frames, system `mpeg4` encoder,
//!   `ffprobe -f m4v`.
//! * `avs2` — `testsrc` 176x144 25fps, 3 frames, system `libxavs2`,
//!   `ffprobe -f avs2`.
//! * `avs3` — crafted AVS3-P2/IEEE1857.10 stream (no AVS3 encoder exists),
//!   `ffprobe -f avs3`.
//! * `apv` — `testsrc` 64x48 25fps, 2 frames 4:2:2 10-bit, system `liboapv`,
//!   `ffprobe -f apv`. The raw APV demuxer frames each access unit with a
//!   4-byte big-endian length prefix; the parser consumes the AUs themselves.
//! * `av1` — `testsrc` 64x48 25fps, 2 frames, system `libaom-av1`, IVF
//!   container, `ffprobe -f ivf`. The parser consumes the IVF frame payloads
//!   (temporal units), not the container headers.
//! * `theora` — raw Theora packets (identification header + two frames) from
//!   a system `libtheora` encode. The VP3 parser is a stateless pass-through,
//!   so only byte passthrough and the `pict_type` first-byte formula are
//!   checked (the live Theora oracle lives in `oracle_video_vp3_parser.rs`).
//! * `cavs` — two crafted I-pictures (`00 00 01 b3`); the CAVS parser is a
//!   `Parser`-trait adapter wrapped in `SimpleParser`, so only the packet
//!   split is checked (its full oracle is the FATE `cavs.mpg` differential in
//!   the `cavs` module tests).
//!
//! # Pos accounting
//!
//! For the raw elementary-stream demuxers (mpegvideo / m4v / avs2 / avs3) the
//! packet `pos` is the byte offset in the file, identical to the parser's
//! `frame_offset`. For APV and AV1 the container adds framing bytes (APV
//! 4-byte length prefixes, AV1 12-byte IVF frame headers + 32-byte file
//! header), so only `size` and `key` are compared there.
//!
//! The tests never invoke C or ffmpeg except for the live ffprobe oracle.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::needless_pass_by_value
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_APV, AV_CODEC_ID_AV1, AV_CODEC_ID_AVS2, AV_CODEC_ID_AVS3,
    AV_CODEC_ID_CAVS, AV_CODEC_ID_H264, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG4,
    AV_CODEC_ID_NONE, AV_CODEC_ID_THEORA, AV_CODEC_ID_VP3,
};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, AVCodecParserContext,
};
use rustmpeg_util::AVPacket;

// ===========================================================================
// helpers
// ===========================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

/// Locate a system tool, walking `PATH` in order and skipping this workspace's
/// own CLI shims (any binary whose `-version` mentions `rustmpeg`).
fn system_tool(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let text = format!("{stdout}{stderr}");
        if text.contains("rustmpeg") {
            continue;
        }
        if text.contains(&format!("{name} version")) {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rustmpeg_parsers_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The IVF frame payloads (temporal units) of an IVF file. The 32-byte file
/// header and the 12-byte per-frame headers are container framing, not parser
/// input.
fn ivf_frames(data: &[u8]) -> Vec<&[u8]> {
    assert_eq!(&data[0..4], b"DKIF", "IVF capture pattern");
    let header_size = u16::from_le_bytes([data[6], data[7]]) as usize;
    assert_eq!(header_size, 32, "IVF header size");
    let mut frames = Vec::new();
    let mut off = header_size;
    while off + 12 <= data.len() {
        let size =
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as usize;
        let start = off + 12;
        let end = start + size;
        if end > data.len() {
            break;
        }
        frames.push(&data[start..end]);
        off = end;
    }
    frames
}

/// The access units of a raw APV file: each AU is preceded by a 4-byte
/// big-endian length prefix (the prefix is demuxer framing, not parser input).
fn apv_aus(data: &[u8]) -> Vec<&[u8]> {
    let mut aus = Vec::new();
    let mut off = 0usize;
    while off + 4 <= data.len() {
        let size = u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
            as usize;
        let start = off + 4;
        let end = start + size;
        if end > data.len() {
            break;
        }
        aus.push(&data[start..end]);
        off = end;
    }
    aus
}

// ===========================================================================
// parser driver (the demuxer loop over the real framework)
// ===========================================================================

/// One emitted packet: `(size, frame_offset, key)`. `key` reproduces
/// libavformat's `parse_packet` rule
/// `(s->key_frame == 1) || (s->key_frame == -1 && s->pict_type == I)`.
/// `pict_type` is the parser context's value at emit time (the VP3/Theora
/// first-byte heuristic is checked against it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PktRec {
    size: usize,
    pos: i64,
    key: bool,
    pict_type: i32,
}

struct Driver {
    s: AVCodecParserContext,
    avctx: AVCodecContext,
    pos: i64,
    pkts: Vec<PktRec>,
}

impl Driver {
    fn new(codec_id: i32) -> Self {
        let registry = rustmpeg_codecs_video::parsers::video_parser_registry();
        let s = av_parser_init(&registry, codec_id).expect("parser init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = codec_id;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        Self {
            s,
            avctx,
            pos: 0,
            pkts: Vec::new(),
        }
    }

    fn record(&mut self, pkt: &AVPacket) {
        let key = (self.s.key_frame == 1)
            || (self.s.key_frame == -1 && self.s.pict_type == 1);
        self.pkts.push(PktRec {
            size: pkt.data().len(),
            pos: self.s.frame_offset,
            key,
            pict_type: self.s.pict_type,
        });
    }

    /// Feed `chunks` through `av_parser_parse2` (the demuxer loop: advance by
    /// the returned index, re-feed the remainder, retry a 0-byte consume once)
    /// then flush with an empty buffer at EOF.
    fn feed_chunks(&mut self, chunks: &[&[u8]]) {
        for chunk in chunks {
            let mut off = 0usize;
            let mut guard = 0usize;
            while off < chunk.len() {
                let (index, pkt) =
                    av_parser_parse2(&mut self.s, &mut self.avctx, &chunk[off..], 0, 0, self.pos)
                        .expect("parse");
                if let Some(p) = pkt {
                    self.record(&p);
                }
                let n = index.max(0) as usize;
                if n == 0 {
                    // Nothing consumed: the demuxer re-feeds the same data
                    // (overread boundary). Guard against a spin.
                    guard += 1;
                    if guard > 8 {
                        break;
                    }
                    continue;
                }
                guard = 0;
                off += n;
                self.pos += n as i64;
            }
        }
        let (_, pkt) =
            av_parser_parse2(&mut self.s, &mut self.avctx, &[], 0, 0, self.pos).expect("parse eof");
        if let Some(p) = pkt {
            self.record(&p);
        }
    }

    /// Feed `data` as one buffer, then EOF.
    fn feed(&mut self, data: &[u8]) {
        self.feed_chunks(&[data]);
    }

    /// Feed `data` split into `chunk`-sized pieces, then EOF.
    fn feed_chunked(&mut self, data: &[u8], chunk: usize) {
        let chunks: Vec<&[u8]> = data.chunks(chunk).collect();
        self.feed_chunks(&chunks);
    }

    fn as_tuples(&self) -> Vec<(usize, i64, bool)> {
        self.pkts.iter().map(|p| (p.size, p.pos, p.key)).collect()
    }
}

/// Compare `(size, pos, key)` lists; `compare_pos` is false for container
/// framing (APV / AV1) where the parser sees unframed bytes.
fn cmp_pkts(actual: &[(usize, i64, bool)], expected: &[(usize, i64, bool)], compare_pos: bool, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: packet count\nactual={actual:?}\nexpected={expected:?}");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.0, e.0, "{what}: pkt {i} size");
        if compare_pos {
            assert_eq!(a.1, e.1, "{what}: pkt {i} pos");
        }
        assert_eq!(a.2, e.2, "{what}: pkt {i} key");
    }
}

// ===========================================================================
// fixtures (embedded hex) + captured FFmpeg 9.1 ffprobe oracle tables
// ===========================================================================

// Auto-generated fixture constants (system FFmpeg 9.1). See module docs.
const MPEG1_HEX: &str = "000001b30400301300fa204000000100000fffff0000010100000001000017ffff0000010100000001b7";
const MPEG1_PKTS: &[(usize, i64, bool)] = &[(25, 0, true), (17, 25, false)];

const MPEG4_HEX: &str = concat!(
    "000001b001000001b58913000001000000012000c48d8800cd0204061443000001b24c61766336332e32342e31303000"
    "0001b3001007000001b61060ad60a606584108307d04063952d853154a22e9bfd029e077fe54a305a3000f10d800c084"
    "3d10d99dc2e62ecf15c1cb36cf26614e79bbe0fd5ef982d2cb8d292dd2a8f0dadb7f67fadb7b77fb7bbb41c8a445245a"
    "45a1c76c7fa5cd696076cf32687120de94af0f090840cd2406a239768ef9f1e08d6b2da60785ffc7ecdf463da0c0a883"
    "8fd66765d2ac1b532c299264922d1c12827b033420eefcaf6ddddacddddbdb6acbdb51bc1b01955ba3d03f76ddb77ddb"
    "6f6d056ab475ec6061c25b602be9c183a1f03144078b80245805f83094bab12e55e589a586e1680d6a2a1040383e806c"
    "7d28812019697dad700ae77b6f808f7b7c370eba0c781a415ec9b2e6c9659cb2af2ca8e58863c2f030ec1001c0a20434"
    "a3ef4e17360e2f1d03c3c02aaeea8f2edb3f062afe365ca59d1cb61f07f648db80c72f1f34a99adb5144651fa229710c"
    "35de9103a01e06d1d81f4da24097b55e84256dd612edeb7aa95d518d3740ad6840bcfd5ee592f6c3ef0000a14ca25078"
    "0fdcfffc06f2accfee4640fa6f37336c8dfa241eb659f906f83969a6d46f616fbda8f1c1f2c1e03f6f078380e47c0f0f"
    "feba6078b805c1802d8f8960c80a74182604f06118186e3d282e070760358c2604b6c0c310c6d0180984c06803240702"
    "9c2094f81e2fff700963030e12db015d4e0c361f02bb01e2e00916017c0c24030763b078880441c1d80d670981981e03"
    "f65f7a7c140d9660e77047f6b6a216ef9aa3cd6bdba8ee7ab2ddf655b2b7fb06fa7dc03c07ec60f0901b83c47fba0f99"
    "00f83e89205035f84c069032407029c2094f81e2fff700970000c14d89019281df0921007a109b49b912e602b7c9e77d"
    "f61bf2b6b5454d54e0e5ac2df772ef94e67dab67dc0c60450f4b140cfa11085283170905e1db23f9d0e3ec06299e1707"
    "60c9bdecaac7daadbfc5fed7efadd80c48a1ac2b81c2ea4442b9305a102a681a32d6d4a9196eb53a541ff573531b9d22"
    "1f0380740f8072748d0f476c24d125b8a873b15563be4420fc71c633ad8dd12e56b1d6c2c34104b6030db80c04c1f3a0"
    "0712e8308fc0784807c1e2bfed07ce80452f0849b2157dbb035f03e6c00e4e830e846a0c228f41862a81f3600f07a041"
    "6418038b38d1717e687a8e0fe72a1ef402c20052320c23294b13264f13c500a7b617f295ff9ceb3c1b968da39b0ee3e0"
    "6f029f80e1f96741e1a00f520f19ffbb82483c0c07e1e168374640681f3bff5309014a3f2e0e9a49435c6c3065c641e0"
    "7fc71ea82c1c24e068d83e6ffee0ac3b4c0f01fc5f150803f1f081c8389d1d0d944e2349d4478292e1c7fe941e060410"
    "567c0c0e441590fcb0183b1ca10b5b28db65951744e3f0664033e0c9c47825e97e0fa792345cd31892b367bdadb7dfb7"
    "52b45bb5b65b1b34d49e2cce5b97e2d1d84303becd9e2e2c6751ffe376206d8a295ea1b54f306cbef40506c80c07420c"
    "0602824030232707cdffbc3d48d841d575a11d5b4c8814ac7020593a8d76bd9dab0980cf80840a31e7818723c601b8c0"
    "93bf9e0377319f881bd5220339bbef5bfefaaca65ef3879f000001b650f053175abdebf70000a15e0000c1433e1fc330"
    "f61c7b7918cbd3da629f8745ef7f000001b6516053ef0000a15e0000c1414bfb490cc3c6a831c0b7d7f818ee9e0a7ff1"
    "380f3175fbd3a42e15f84c69"
);
const MPEG4_PKTS: &[(usize, i64, bool)] = &[(1176, 0, true), (38, 1176, false), (46, 1214, false)];

const AVS2_HEX: &str = concat!(
    "000001b0201480b0024122604e2400100001582645101a411d0249134094499025890610d0a209022912438423080000"
    "01b2786176733220656e636f646572000001b30000ffff001103280c0000010000acfd6050ce90a032b076151889dce5"
    "646a46e8e22a583ba05e42956ffdf5789b824bd9898687952773ead182890e923ccd67f1b9342812f8459a11e2a0300a"
    "3d9748e9171dd1692bb0e619152081543bb913a17d47c3ff2650d8fe3ad85ca6dbcde02ce517399e59f15bbef88cca80"
    "6c5042e3c649c59b131c5184f7c93fb4c9f796b7c5b43c57043c0528953bb2c838ebd66d578d88f0ce627363d65784f7"
    "1deaaddc465fdb2fa64749cf64f3d4fc876fbd1b27f41ff535112f1bec93ceaaf541a9ea198e71eb0f90afe4ca9fb504"
    "85d27d6e6f9d5632087d20f969ac00e749007bd567a90901366726a33e204be4876ec885c625897f6d80e94e20c38f26"
    "c279eda4d018629bdf5ed685411eedb1877af605f6c842eb619dbe45c3f42772d4a52274c370849728666609533c897c"
    "43a302e24e94259c6e4522923ba537a1fc396c92b4f469ca8ec0811e062b81d7c9577bcc217f638b09ab5b1bfb7ba2ed"
    "63a40864e520f104d4f9400a51668ea6078ebadbbb2562fa6f48d730daf8e135f35bc90bf24b425ef275391e9ee09c2b"
    "89d8c056ebb6c3497ab582546e4f54f902946db683e9a8a1d4878fc74b521bf079ea56abfcc6704c8cc0f9977d396f3b"
    "df57e89b6bbbd1d988001ffa5f5b743de5eec529829c2bc352a71af157345069771c8f81bf966ccb88e7ae07f4cf90d8"
    "a1398137f93eed7d131576702b9420181c884d6f271014a1fc340c84fe92bb8bafffec6360951dd360199725d2567069"
    "320a14614817301a974de62f664e018103c8da8e08047486380741d2cd2c2db8f3a2b6557c78751b37bc9656b2f01b29"
    "8636decfdc4f680789029b4ae93cf748fa5a0a004455eacb78ae24631b5ff82be9dd4e73de8b1893e28f536e7c045c19"
    "aeec2307ba672ac85bb6bd89296ce17a7fe8522fd881558047c9a6712f6a4625dc8307f664515cf39e966b8663e05b73"
    "b10a54c6dc109571c4555e870706a380fc71500a075fde4a3acbad0f97b22e5c08c7cd75d222802db478b1cd6e71bfac"
    "2316561f2d61f4a9f4ef50ea3a28223c1f2fcf98ef768586ddc68dea9203c276fc9fcf5a2faeac30d65ce6cf8657def5"
    "5fd69acc96ba62aeee9632974fc6f1701ccf35baefd17cba06c55bc2568829188b21ca26efd2f5f9a7fd3622cd6f963e"
    "0a6441ba7229108caf68bf3cb2fb7b105002ad46f1924fef3faa658faf7b847c600fa5739baf2739f0fbaf1bbb34a1c8"
    "58df4ea1b67d585f9ede3d4c65e1514cff9b2b99ab052f8a6fe19956b1f376cd783460ee8bf964a4ec8b42a7b58bf68e"
    "0373537a6c8e04daad23466d5adc495ca878f0d4116220d1a3641a5abcfeaca0d9866ef08bd0260f2ad1d25a1abdd19e"
    "a82323165e1af89eaf4fb2758d73ec9d8a04c2416ffa7c32cbf822b00287d2a55112d16d421026da35d4241e4a2fca73"
    "7cce749a8f90211a39eb1b62a253e996a6d35f73a36fc38c60c5c27e058b24623b26698fa2232f38382e606d943e8206"
    "7fe7798fc59580639bd2f9ba4dc50710634d77455f4ecf368599b4667563fd57def3b6aa31fe153d5abccfe9cf8f72e6"
    "4b5db2bff291608f590da88df1edce90c030991dd4359757ca79c43012b4eb2036dbe19007320aa550de72917eab33c1"
    "0d50142887a766768e05bf669f2d246a16d40c7a0be37f782e0ac997d34127342e2b56299eb0ec1200e28498f3564239"
    "a626166bb104aadcb65592a99cc36339c37416e77efb7f8948c5f972adcfab2ba8448c2a92b6bf5019ae5bae75a137dc"
    "c2b02d0109eb2366d72a9abf2feab5fd49a418101677c17900149e653a40fc6fa9c0742e021d4bb637c993fa983db710"
    "475f56c1557937c650af49c73400eace8081b9aadb87ecbc11c72386c15fcf0399bfab0cc64659b79e39139509b1856b"
    "cd2cac86ca317750f184d89aee7e4b21be7e28af268c6ad05006f90d876cfc314ba47b20f49cc4dc9f70a4004c14d560"
    "937b0e9756334493cf425b1343a2f2e29e160884f2063902973b9249a9bab37d15b641a14467d4e0a342cbf83e18f6f5"
    "117b1327ffa5f1fc9e266913e4e90af306893bb2245a1a268fd96903b1995b069fa9ff31a7dcf97a8aa2760e520de391"
    "008a85f03158433db5de178c58bd4060670470be21ff35871f42787f18227978f5207c419c8a61433d5a3cac0fd0a473"
    "95e832217f3508df39aa87987fb04cefeb491e83f0ffe38bf6c87f7c0be561c4fa8c3d68d7a31c1f8785c120297228c5"
    "0a1e69d3649ee8718ed6ac16ce36ef6371cd609c409b582099b870c42a118c71a3f471c9ca4d0984ca30f5edb2e02198"
    "c2481012312f49f82bf864208af3f82b4efffe60cba171f6f9bc24f8dff22a4fee6a86e778a7927ae5ea8599d37cda25"
    "ba5ad08dc513cb510e0002fe29577b4a28d5bf83e6bcc7e9ce088fb4a678ab31e85b211b19073f9bd9a61a361e698af5"
    "6c73a7284ed29af538666ecabe01d404416844985b03992c57a52298b0f88b2f0e525db59233e6e9609be48242aeff05"
    "3b377b3e5b788732a0c002e58b7ea6645096167541e4ce12e30856f27fbba020000001b60000ffffc04a904651260000"
    "01000060300371c109d31de41bc3eb2c261b043a77ec2a0c9d73fb5a3e1749b941d2529bac172aacee06384954ce41eb"
    "4a4bbee9f85aed2f5ee08ca5c8c5313553b2fad0524744f18f1ef87b3dae8bd25587efc040000001b60000ffff809a81"
    "086554c0000001000060300079e020"
);
const AVS2_PKTS: &[(usize, i64, bool)] = &[(1904, 0, true), (101, 1904, false), (26, 2005, false)];

const AVS3_HEX: &str = concat!(
    "000001b022008008000c12030000000000000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a000001"
    "b63c3c3c3c3d3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c000001b63c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c"
    "3c3c3c3c3c000001b35a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
);
const AVS3_PKTS: &[(usize, i64, bool)] = &[(45, 0, true), (28, 45, false), (28, 73, false), (28, 101, true)];

const APV_HEX: &str = concat!(
    "00000779615076310000077101000100211e40000040000030220000000000400002200000ea20000000075100140000"
    "0000031b000001c900000259202020005b683e55d43799c547317a758cc5e8ceb0fee98a21a9cebdf774d7fdceb59ae2"
    "2af6e0c35a92fbb1caeea79290727c743d4a62066bf562de04d9fb3148a42c1b52ca9fac2fb7fbaa81ed68da9018db70"
    "5217f9209b6a6dad86753533faf6cfc37bcabfd719d111b68888da2d1b446d1b6cd185a2a76b5b6888c5b642fcff7fef"
    "ef5ba507ce441f39507c96841f39f7fbefbfdf73df3bef97d743ae641f39507d8686f60c14435e8acec93e99a8697544"
    "cde6919b3e930f3e6f7acbb2f93fcd6d3b9fa46c894b0907c93fc711789b5e22f6bc78bda7698989c53131cf78fbfdf7"
    "c5f3ba65b141eed4395b7cd868e051af4947619c6654739f6a8563f4bab8da4bb954d2c5eafba97563437bb4452e06ae"
    "e97faefb2858e9ca96ce50a6d33edd55f2d79b452eeea2d67bf55afe8fb579652ea2a2a72d7d31a937593cc3d487cfc4"
    "1f3ce98aa78804cc7688a5c835044f241f37d07ce541f39107ce541f25a107ce541f39107ce541f37d07c6d4d5d57752"
    "684cdfaad2ca5db2a2bd53a9cb46a4ceea8fa1165a5591ab987bd4ba34d9fb5a13fc54fa5dff6dbd78f93741f1753656"
    "ecb1950413e2353e775514cd41cb6da5b7b2145f6966a6c149e41ad7d54b657cddf5234533d56594ba890fb326a7d7b8"
    "1a90a4dd198af053876f7f5862a2cee8bab22f56bee4d30457b2224d5d6711a4527d661146225d434a32d6a66aba1344"
    "eb1a6918ed81cd7aa87eb466f649c941544b7decffea687d7ce5534788b579fb28d4af8c440a71a92ca8b48910d2418d"
    "020c916859c29d1d55c2600a9145ddb6ec357a9f8fb17f7ada7baafbead9b9a1629fa0f11d955d3eba88ae2e463c9852"
    "547af87e44d1f2a3a544bf45ad98869d6284eaeae27d50ac68a22e351145c2b509e291607d10122ea533248ac553a8a1"
    "13f8869d224b8326cac28a58964aa4a4a8a4f510affedbc779002f25648ba686882861b36ba19e472509f3d379a9cc94"
    "8a53ca5beb1ca2d9d3f7148b277d4fcd26af745facaf38d2eb65dded4aa8eb520659b6bded7a4db2e56c3aa53856a5b1"
    "ad5bfc29af7947a66b7cea92da9f8562fd333ae3545037bfbeac84764a049cce45544a91222c893461a980a314570a31"
    "1a4fae0a92b4aecebe4988b99cbea1f57f2f85a72735427cb3ad48967e34ccde6175cdb68b74e25563b2636887b4bebb"
    "6ae3ea6c71f56fa99d5c76cfd46f5e7f6bd58ca5e333e7a5ed132a25772c15049f41c98dc5178a442f1a627527a6276f"
    "131f54cf13bbbef9df777cee9a2c4aee582a093e83bb1d180c8f0fd0df52a795ada855e569172d8f9ffea7ef0ffe7c02"
    "679cabbd09f063a56963faae7ebfb0c58d2dfc93769323d12bb960a824fc112bb960a824fa05c44aee582a093f044aee"
    "582a093e80e9c4aee582a093f044aee582a093e817112bb960a824fc112bb960a824fa3f9283802f442b888cb8ec9e01"
    "163270817e89f8840495a366d18ad61f45251754424a535af64bbd6eab654febf67fb7d6a7f3f99d6058beda7efcf384"
    "4556b5e8db685511993840b8420243302fd1bcc9412568dd163ad737bf1148a9a4adb36cfaf0abda997f4bda6de3782b"
    "d19cc13bffbe9c7be24e6b1f4a724af6484201083df0442b491e1768489627db48ef1f496b363ab74f68cd4e473effed"
    "4faa1060044d0812c76bd3493d56e1fcf6484a0215e5e268528e05da55ca8049a6d2b2fdea777838a39a6a6fbaab753a"
    "d56f9d930fca4793ad659dec182b7851864fe9c4e14ba1132d053b4da2230e9112c4d1b8b5dcb078529ce1ba359d2df8"
    "7da697f35292e279b8d4bad83fe06ede343b7093e9f59ebbadde9f25d515905eb19a955ff8d7abf72512f3a4a16eee57"
    "48812ff52953b6df5f2d1af39fff5eae78eba5a9b62a356fbe34677b67e94cf7999e97b44caabcb1ab78a094fa167563"
    "245e285f92f117b5e28b697b5f698989d45f09898e7a6277fbefbefb974d0eaf2c6ade28253e82368a1470d057b44e77"
    "ffb13425ed9d1df5738345ac1a7c1d4631b53f1521ad111457cfa953a29295dd4bfa5dd7768a41337a878cb7f6a13e6d"
    "bcfa9d345358b79e345efa9fabde21569bea92cbcec73ad6dffd104b56af2c6ade28253f055e58d5bc504a7d03a2af2c"
    "6ade28253f055e58d5bc504a7d02eeaf2c6ade28253f055e58d5bc504a7d03a2af2c6ade28253f055e58d5bc504a7d02"
    "66a955128da6e0424231173cb51e02c387a54852384494a1c05fee24e02e5c23e7b656fea4449ee0c77533ffe766526b"
    "3d8254acabe55cad953aa544ea72935b89a44fef4a9462b0157748d7a2756e0168ab8445a562570a664023c4c3070f5d"
    "d19dc10892924c405feec97aabf2fe70a33f5bbd65a368d634ce444532fed3c9abb4dc55ea4e55a575e1b7a4662dade3"
    "874efc88375484321db888465a285cd1428250f4b6444b1c5d2cc017fba151167da0ba7e0520a50a058608c3c144b159"
    "a11373445502dc02223e66e24046a1a0c6ed34bf0384b9dda5604545860943d7352acb089292d000bfdc7fce8f592d42"
    "c928195cb46615238bcd5f3dda87015d2a4b6e9a57d108b6b54d57ea614f097e4d11e57886b5fbe941426b7fb8000007"
    "82615076310000077a01000100211e40000040000030220000000000400002200000eb40000000075a00140000000003"
    "24000001ca00000258202020005b683e55d43799c547317a758cc5e8ceb0fee98a21a9cebdf774d7fdceb59ae22af6e0"
    "c35a92fbb1caeea79290727c743d4a62066bf562de04d9fb3148a42c1b52ca9fac2fb7fbaa81ed68da9018db705217f9"
    "209b6a6dad86753533faf6cfc37bcabfd719d111b68888da2d1b446d1b6cd185a2a76b5b6888c5b642fcff7fefef5ba5"
    "07ce441f39507c96841f39f7fbefbfdf73df3bef97d743ae641f39507d8686f60c14435e8acec93e99a8697544cde691"
    "9b3e930f3e6f7acbb2f93fcd6d3b9fa46c894b0907c93fc711789b5e22f6bc78bda7698989c53131cf78fbfdf7c5f3ba"
    "65b141eed4395b7cd868e051af4947619c6654739f6a8563f4bab8da4bb954d2c5eafba97563437bb4452e06aee97fae"
    "fb2858e9ca96ce50a6d33edd55f2d79b452eeea2d67bf55afe8fb579652ea2a2a72d7d31a937593cc3d487cfc41f3ce9"
    "8aa78804cc7688a5c835044f241f37d07ce541f39107ce541f25a107ce541f39107ce541f37d07c6d4d5d57752684cdf"
    "aad2ca5db2a2bd53a9cb46a4ceea8fa1165a5591ab987bd4ba34d9fb5a13fc54fa5dff6dbd78f93741f1753656ecb195"
    "0413e1753ec7aa8a66a0e5b6d31bd90a2fb4b35360a5720d6beaa782be6efa91a2d9eab2ca5d4487d99353ebdc0d4852"
    "6e8cc578296c54649d7fa8315b918e8bab22f56bd68bd32467b2224d6d6f11a4527d761146229aa1a50d635335557be8"
    "8d6b4d232dbdfcd7a8bfeb466f62cfa505512df7b17feb687d7ce5534788a96d1d546653c1110293a5da8b48910d36c6"
    "810a48b42ce14e8eaae131fab51674e59b57a9f8fb171eb69eeabefab66fba1625fa0f121955d3eba88ae2e463c98515"
    "47aa11f9134212a3a5453ba2d7cc434e5c741808ab75513ea8f1908a22e351145c2b7f516a4b83f44048a8a5b3248ac5"
    "57945089fc434e3ce82cc1e3a99536954b128c5b8a5495149e98fb49a919e01829cd9174d0d0f50c366d7433c8e4a13e"
    "7a6f353992914a794b7d63945b3a7ee29164efa9f9a4d5ee8bf595e71a5d6cbbbda9551d6a40cb36d7bdaf49b64cacfe"
    "ab2d854a631ad5bfc29af7947a66b7cea92da9f02b17e999d71aa281bdfdf56422b2502566f22aa25491116449a30d4c"
    "00a314570a311a4fae0a92b4aecebe4988b99cbea1f57f2f85a72735427cb3ad48967e34ccde6175cdb68b74e25563b2"
    "636887b4bebb6ae3ea6c71f56fa99d5c76cfd46f5e7f6bd58ca5e333e7a5ed132a25772c15049f41c98dc5178a442f1a"
    "627527a6276f131f54cf13bbbef9df777cee9a2c4aee582a093e83bb1d180c8f0fd0df52a795ada855e569172d8f9ffe"
    "a7ef0ffe7c02679cabbd09f063a56963faae7ebfb0c58d2dfc93769323d12bb960a824fc112bb960a824fa05c44aee58"
    "2a093f044aee582a093e80e9c4aee582a093f044aee582a093e817112bb960a824fc112bb960a824fa10e2a0e009d10a"
    "e2252c0b2780460c9c702fd15d8840495a366d16ade2735251754424a535af64bbd6eab654febf67fb7d6a7f3f99d605"
    "8beda7efcf3844856f5d8e3685c433290b2fc8420243302fd1bd49412e744e8b1d6799e388a454d25699b7faf0abda99"
    "7f4bda6de3782bd19cc13bffbef8f7c49cde36952455ecb04212a2f7c110ad24785da122589f6d23cc6d262cd86add68"
    "97a9c8e7dffc27d508300226844963b5e9a41eab30fe7b2022808679c6268724702ed2ae54027d452b4f92a777838a39"
    "a6fbeea8fa9d6ab531ad30fca75e4eb59677b060ade146193fa76ce14ba1132d053b4da2230e9112c4d1b8b5dcb07852"
    "9ce1ba359d2df87da697f35292e279b8d4bad83fe06ede343b7093e9f59ebbadde9f25d515905eb19a955ff8d7abf725"
    "12f3a4a16eee5748812ff52953b6df5f2d1af39fff5eae78eba5a9b62a356fbe34677b67e94cf7999e97b44caabcb1ab"
    "78a094fa167563245e285f92f117b5e28b697b5f698989d45f09898e7a6277fbefbefb974d0eaf2c6ade28253e82368a"
    "1470d057b44e77ffb13425ed9d1df5738345ac1a7c1d4631b53f1521ad111457cfa953a29295dd4bfa5dd7768a41337a"
    "878cb7f6a13e6dbcfa9d345358b79e345efa9fabde21569bea92cbcec73ad6dffd104b56af2c6ade28253f055e58d5bc"
    "504a7d03a2af2c6ade28253f055e58d5bc504a7d02eeaf2c6ade28253f055e58d5bc504a7d03a2af2c6ade28253f055e"
    "58d5bc504a7d027ea954d28da6e0422231173cb51e02c387a54852384494a1c05fee26e1da105c23e7b656fef1127b83"
    "1dd4cfff9cb29359ec12a5655f2ae56ca9d52a2753949adc4d227f7a54a31580abba46ad132b8013455fc45e5a2570a6"
    "6484789860e1ebba33b821125249880bfdd92f558667de1467cafbd65abe8d634ce445a997f69e4d5da6e2af5272ad2b"
    "af0dbd23316d6f1c3a77e440ba38419b0519c548465a284a92e8250f4cbfb1c5d2cc017fba0a22c7e82f9f815d828161"
    "8234f0512c566844d1b540b700888f99b89011888871b34d2fb0a04b9dda5618b8b0c1287ae6a5596112525a0017fb8f"
    "f8d1f3254a2a92ff27968cc2a47179abe7bb50db6b5d2a4b6e9a56d108b6b54d57ea614f097e4d11e57886b5ffe94142"
    "6b7fb8"
);
const APV_PKTS: &[(usize, i64, bool)] = &[(1913, 0, true), (1922, 1917, true)];

const AV1_HEX: &str = concat!(
    "444b4946000020004156303140003000190000000100000002000000000000008c010000000000000000000012000a0d"
    "20000002aff79b5f240434008032f80214002e40082182892cbadc852668f439e4f35f7db9b09481966c54337b181ffd"
    "783fa502bffb24ac2c3c61fce3b81245bae306c91f0b9d5decac745f5d472584f30d79e1cbd2ed8a3b6ebe3bd7278cb5"
    "bf27fa17fba7bf70ba4ba574e013f4f2b11004bc1302fd82bcc1704de5973bac81ee22cff87629946ec1135fd31dff14"
    "e92b54dfb3c1b35bfad18b3e038d1731da3b373800890c2b8dd2d8f3daf26de86899fa59f27a9c0288761f1287420b6c"
    "80a32c05a3800ed4047aff8625766c958924a3abd04c6923ae33a915944bb0555a1953027752a517872cc71d1d09d151"
    "0b7d88ed9ced1fb3e01c3a146005045f21ecfad2dadd642001d7c463778f4ed8520546a7fe577c94f5261d6995084223"
    "8269e2009e85e4eda17bd607cac89dbc47ff3ea12cad4d0760a28c3921ed7af7fdba9aac61bf233ea11548616cdbea7c"
    "cc9caa8dc8155c4e5f6091d5956bd8cac64b28a4f2ffffc3e19cea2278bf412faecb394f8504fa6577b92b1449ee57d9"
    "652a8da583b8caa02c0000000100000000000000120032283201e040000003600010430514041100d00ae3f0e4b55993"
    "44780ef013b042a70d49f3d53dcc4274"
);
const AV1_PKTS: &[(usize, i64, bool)] = &[(396, 32, true), (44, 440, false)];

const THEORA_RAW_0: &str = "807468656f72610302010004000300004000003000000000001900000001000001000001000000007cd8";
const THEORA_RAW_4: &str = "5fa9a1da3c60f9e50d1800";
const THEORA_RAW_5: &str = concat!(
    "5fa9a324923883d0df22728a7228f437a1c101f0b2218ba9edd9ca3a92a270b6a736c8e7a4a8104c0635a00011b42018"
    "c6cf26ab8c"
);

// ===========================================================================
// registry structure
// ===========================================================================

const VIDEO_PARSER_NAMES: &[&str] = &[
    "apv", "av1", "avs2", "avs3", "cavsvideo", "mpeg4video", "mpegvideo", "vp3",
];

#[test]
fn registry_structure() {
    // The full C declaration order: 69 externs, parsers.c order.
    let order = rustmpeg_codecs_video::parsers::C_PARSER_DECL_ORDER;
    assert_eq!(order.len(), 69);
    assert_eq!(order[0], "ff_aac_parser");
    assert_eq!(order[6], "ff_apv_parser");
    assert_eq!(order[11], "ff_cavsvideo_parser");
    assert_eq!(order[46], "ff_mpeg4video_parser");
    assert_eq!(order[47], "ff_mpegvideo_parser");
    assert_eq!(order[61], "ff_vp3_parser");
    assert_eq!(order[68], "ff_xwd_parser");

    // parser_list(): the 8 video descriptors in C order.
    let list = rustmpeg_codecs_video::parsers::parser_list();
    let names: Vec<&str> = list.iter().map(|d| d.name).collect();
    assert_eq!(names, VIDEO_PARSER_NAMES);
    // The video slice is a subsequence of the C declaration order.
    let positions: Vec<usize> = VIDEO_PARSER_NAMES
        .iter()
        .map(|n| {
            let extern_name = format!("ff_{n}_parser");
            order
                .iter()
                .position(|e| *e == extern_name)
                .unwrap_or_else(|| panic!("{extern_name} in C order"))
        })
        .collect();
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    assert_eq!(positions, sorted, "video slice in C order");

    // av_parser_iterate(): walk, terminate, restart.
    let mut opaque = 0usize;
    let mut walked = Vec::new();
    for _ in 0..VIDEO_PARSER_NAMES.len() {
        let d = rustmpeg_codecs_video::parsers::av_parser_iterate(&mut opaque)
            .expect("iterate");
        walked.push(d.name);
    }
    assert_eq!(walked, VIDEO_PARSER_NAMES);
    let at_end = opaque;
    assert!(rustmpeg_codecs_video::parsers::av_parser_iterate(&mut opaque).is_none());
    assert_eq!(opaque, at_end, "cursor not advanced past the end");
    let mut far = usize::MAX;
    assert!(rustmpeg_codecs_video::parsers::av_parser_iterate(&mut far).is_none());
    let mut restart = 0usize;
    assert_eq!(
        rustmpeg_codecs_video::parsers::av_parser_iterate(&mut restart)
            .unwrap()
            .name,
        "apv"
    );

    // video_parser_registry() / video_parser_init().
    let registry = rustmpeg_codecs_video::parsers::video_parser_registry();
    assert_eq!(registry.parsers().len(), VIDEO_PARSER_NAMES.len());
    for (name, codec_id) in [
        ("apv", AV_CODEC_ID_APV),
        ("av1", AV_CODEC_ID_AV1),
        ("avs2", AV_CODEC_ID_AVS2),
        ("avs3", AV_CODEC_ID_AVS3),
        ("cavsvideo", AV_CODEC_ID_CAVS),
        ("mpeg4video", AV_CODEC_ID_MPEG4),
        ("mpegvideo", AV_CODEC_ID_MPEG1VIDEO),
        ("vp3", AV_CODEC_ID_VP3),
    ] {
        let s = rustmpeg_codecs_video::parsers::video_parser_init(codec_id)
            .unwrap_or_else(|| panic!("init {name}"));
        assert_eq!(s.parser.unwrap().name, name);
        assert!(s.priv_data.is_some(), "{name}: priv_data");
    }
    // The mpegvideo parser handles MPEG-1 and MPEG-2; vp3 handles the VP3
    // family. Unhandled codecs (H264 scaffold, NONE, audio) are refused.
    assert_eq!(
        rustmpeg_codecs_video::parsers::video_parser_init(AV_CODEC_ID_NONE),
        None
    );
    assert!(rustmpeg_codecs_video::parsers::video_parser_init(AV_CODEC_ID_H264).is_none());
    let s = av_parser_init(&registry, AV_CODEC_ID_THEORA).expect("theora");
    assert_eq!(s.parser.unwrap().name, "vp3");
}

#[test]
fn extern_constructors() {
    // Each extern constructor returns the module's descriptor (value equal).
    let pairs: [(&str, rustmpeg_codec_core::parser::AVCodecParser); 8] = [
        ("apv", rustmpeg_codecs_video::parsers::ff_apv_parser()),
        ("av1", rustmpeg_codecs_video::parsers::ff_av1_parser()),
        ("avs2", rustmpeg_codecs_video::parsers::ff_avs2_parser()),
        ("avs3", rustmpeg_codecs_video::parsers::ff_avs3_parser()),
        ("cavsvideo", rustmpeg_codecs_video::parsers::ff_cavsvideo_parser()),
        ("mpeg4video", rustmpeg_codecs_video::parsers::ff_mpeg4video_parser()),
        ("mpegvideo", rustmpeg_codecs_video::parsers::ff_mpegvideo_parser()),
        ("vp3", rustmpeg_codecs_video::parsers::ff_vp3_parser()),
    ];
    for (name, desc) in pairs {
        assert_eq!(desc.name, name);
        assert!(
            desc.codec_ids.iter().any(|&id| id != AV_CODEC_ID_NONE),
            "{name}: codec_ids"
        );
    }
    // mpegvideo handles both MPEG-1 and MPEG-2; vp3 the whole VP3 family.
    let mv = rustmpeg_codecs_video::parsers::ff_mpegvideo_parser();
    assert!(mv.handles(AV_CODEC_ID_MPEG1VIDEO));
    let vp3 = rustmpeg_codecs_video::parsers::ff_vp3_parser();
    assert!(vp3.handles(AV_CODEC_ID_THEORA));
    assert!(vp3.handles(AV_CODEC_ID_VP3));
}

// ===========================================================================
// per-parser end-to-end (embedded oracle tables)
// ===========================================================================

#[test]
fn mpeg1_end_to_end() {
    let data = hex_bytes(MPEG1_HEX);
    let mut d = Driver::new(AV_CODEC_ID_MPEG1VIDEO);
    d.feed(&data);
    cmp_pkts(&d.as_tuples(), MPEG1_PKTS, true, "mpeg1");
}

#[test]
fn mpeg4_end_to_end() {
    let data = hex_bytes(MPEG4_HEX);
    let mut d = Driver::new(AV_CODEC_ID_MPEG4);
    d.feed(&data);
    cmp_pkts(&d.as_tuples(), MPEG4_PKTS, true, "mpeg4");
}

#[test]
fn avs2_end_to_end() {
    let data = hex_bytes(AVS2_HEX);
    let mut d = Driver::new(AV_CODEC_ID_AVS2);
    d.feed(&data);
    cmp_pkts(&d.as_tuples(), AVS2_PKTS, true, "avs2");
}

#[test]
fn avs3_end_to_end() {
    let data = hex_bytes(AVS3_HEX);
    let mut d = Driver::new(AV_CODEC_ID_AVS3);
    d.feed(&data);
    cmp_pkts(&d.as_tuples(), AVS3_PKTS, true, "avs3");
}

#[test]
fn apv_end_to_end() {
    let file = hex_bytes(APV_HEX);
    let aus = apv_aus(&file);
    assert_eq!(aus.len(), 2, "apv: two access units");
    let mut d = Driver::new(AV_CODEC_ID_APV);
    d.feed_chunks(&aus);
    // pos is not comparable: the APV demuxer counts the 4-byte length
    // prefixes, the parser sees the AUs. size + key are.
    cmp_pkts(&d.as_tuples(), APV_PKTS, false, "apv");
}

#[test]
fn av1_end_to_end() {
    let file = hex_bytes(AV1_HEX);
    let tus = ivf_frames(&file);
    assert_eq!(tus.len(), 2, "av1: two temporal units");
    let mut d = Driver::new(AV_CODEC_ID_AV1);
    d.feed_chunks(&tus);
    // pos is not comparable: the IVF demuxer counts the container headers.
    cmp_pkts(&d.as_tuples(), AV1_PKTS, false, "av1");
}

#[test]
fn theora_vp3_passthrough() {
    // The VP3 parser is a stateless pass-through: every packet is emitted
    // unchanged and pict_type follows the first-byte formula
    // `(b0 & 0x40) ? P : I` for THEORA.
    let pkts: [&[u8]; 3] = [
        &hex_bytes(THEORA_RAW_0),
        &hex_bytes(THEORA_RAW_4),
        &hex_bytes(THEORA_RAW_5),
    ];
    let mut d = Driver::new(AV_CODEC_ID_THEORA);
    d.feed_chunks(&pkts);
    assert_eq!(d.pkts.len(), 3, "theora: three packets");
    for (i, (rec, raw)) in d.pkts.iter().zip(&pkts).enumerate() {
        assert_eq!(rec.size, raw.len(), "theora pkt {i} size");
        let b0 = raw.first().copied().unwrap_or(0);
        // THEORA: pict_type = (b0 & 0x40) ? AV_PICTURE_TYPE_P : AV_PICTURE_TYPE_I
        let (want_pict, want_key) = if b0 & 0x40 != 0 {
            (2, false) // P
        } else {
            (1, true) // I -> key (key_frame stays -1)
        };
        assert_eq!(rec.pict_type, want_pict, "theora pkt {i} pict_type (b0={b0:#04x})");
        assert_eq!(rec.key, want_key, "theora pkt {i} key (b0={b0:#04x})");
    }
}

#[test]
fn cavs_wiring() {
    // Two crafted I-pictures (00 00 01 b3 + payload). The CAVS parser splits
    // at the second picture start code; the SimpleParser adapter forwards the
    // packet split unchanged.
    let data = [
        0x00, 0x00, 0x01, 0xb3, 0x11, 0x22, 0x33, 0x44, // I-picture 1
        0x00, 0x00, 0x01, 0xb3, 0x55, 0x66, 0x77, 0x88, // I-picture 2
    ];
    let mut d = Driver::new(AV_CODEC_ID_CAVS);
    d.feed(&data);
    assert_eq!(d.pkts.len(), 2, "cavs: two pictures");
    assert_eq!(d.pkts[0].size, 8, "cavs pkt 0 size");
    assert_eq!(d.pkts[1].size, 8, "cavs pkt 1 size");
    assert_eq!(d.pkts[0].pos, 0, "cavs pkt 0 pos");
    assert_eq!(d.pkts[1].pos, 8, "cavs pkt 1 pos");
}

// ===========================================================================
// chunk invariance (the ff_combine_frame overread path)
// ===========================================================================

#[test]
fn chunk_invariance() {
    // The find_frame_end-based parsers must produce the same packet list for
    // every chunking, including one byte at a time (start codes split across
    // calls -> negative next -> overread).
    let cases: &[(&str, i32, Vec<u8>, &[(usize, i64, bool)])] = &[
        ("mpeg1", AV_CODEC_ID_MPEG1VIDEO, hex_bytes(MPEG1_HEX), MPEG1_PKTS),
        ("mpeg4", AV_CODEC_ID_MPEG4, hex_bytes(MPEG4_HEX), MPEG4_PKTS),
        ("avs2", AV_CODEC_ID_AVS2, hex_bytes(AVS2_HEX), AVS2_PKTS),
        ("avs3", AV_CODEC_ID_AVS3, hex_bytes(AVS3_HEX), AVS3_PKTS),
    ];
    for (name, codec_id, data, expected) in cases {
        for chunk in [1usize, 2, 3, 7, 13, 64, 100, 512, data.len()] {
            let mut d = Driver::new(*codec_id);
            d.feed_chunked(data, chunk);
            cmp_pkts(&d.as_tuples(), expected, true, &format!("{name} chunk {chunk}"));
        }
    }
    // APV reassembles across calls too (signature scan), but the parser input
    // is the concatenated AUs (no length prefixes).
    let file = hex_bytes(APV_HEX);
    let aus = apv_aus(&file);
    let mut joined = Vec::new();
    for au in &aus {
        joined.extend_from_slice(au);
    }
    for chunk in [1usize, 2, 3, 7, 13, 64, 100, 512, joined.len()] {
        let mut d = Driver::new(AV_CODEC_ID_APV);
        d.feed_chunked(&joined, chunk);
        cmp_pkts(&d.as_tuples(), APV_PKTS, false, &format!("apv chunk {chunk}"));
    }
}

// ===========================================================================
// live ffprobe 9.1 oracle
// ===========================================================================

fn ffprobe_packets(ffprobe: &Path, path: &Path, fmt: &str) -> Vec<(usize, i64, bool)> {
    let out = Command::new(ffprobe)
        .args([
            "-v", "error", "-f", fmt, "-show_packets",
            "-show_entries", "packet=size,pos,flags", "-of", "csv=p=0",
        ])
        .arg(path)
        .output()
        .unwrap_or_else(|err| panic!("ffprobe {path:?}: {err}"));
    assert!(
        out.status.success(),
        "ffprobe {path:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let mut pkts = Vec::new();
    for line in text.lines() {
        // csv: size,pos,flags ; some demuxers (avs3/libuavs3d) print a
        // version banner to stdout — only csv-shaped lines are packets.
        let parts: Vec<&str> = line.trim().split(',').collect();
        if parts.len() != 3 {
            continue;
        }
        let (Ok(size), Ok(pos)) = (parts[0].parse::<usize>(), parts[1].parse::<i64>()) else {
            continue;
        };
        pkts.push((size, pos, parts[2].contains('K')));
    }
    pkts
}

/// Write `file_bytes` (the container/raw file), run ffprobe, and compare its
/// packet list with the embedded oracle table AND with the Rust parser driven
/// over the same fixture. `compare_pos` is false for container framing.
#[allow(clippy::too_many_arguments)]
fn live_check(
    ffprobe: &Path,
    dir: &Path,
    name: &str,
    fmt: &str,
    file_bytes: &[u8],
    driver: Driver,
    compare_pos: bool,
    expected: &[(usize, i64, bool)],
) {
    let path = dir.join(format!("{name}.{fmt}"));
    std::fs::write(&path, file_bytes).unwrap();
    let fp = ffprobe_packets(ffprobe, &path, fmt);
    cmp_pkts(&fp, expected, compare_pos, &format!("ffprobe {name}"));
    cmp_pkts(&driver.as_tuples(), expected, compare_pos, &format!("rust {name}"));
}

#[test]
fn ffprobe_live_oracle() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        eprintln!("ffprobe not found on PATH; skipping live oracle");
        return;
    };
    let ver = Command::new(&ffprobe)
        .arg("-version")
        .output()
        .expect("ffprobe -version");
    let ver_text = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_text.contains("9.1"),
        "expected FFmpeg 9.1 ffprobe, got: {ver_text}"
    );
    let dir = temp_dir("oracle");
    let mut checked = 0usize;

    // Raw elementary streams: pos is comparable.
    let mpeg1 = hex_bytes(MPEG1_HEX);
    let mut d = Driver::new(AV_CODEC_ID_MPEG1VIDEO);
    d.feed(&mpeg1);
    live_check(&ffprobe, &dir, "mpeg1", "m1v", &mpeg1, d, true, MPEG1_PKTS);
    checked += 1;

    let mpeg4 = hex_bytes(MPEG4_HEX);
    let mut d = Driver::new(AV_CODEC_ID_MPEG4);
    d.feed(&mpeg4);
    live_check(&ffprobe, &dir, "mpeg4", "m4v", &mpeg4, d, true, MPEG4_PKTS);
    checked += 1;

    let avs2 = hex_bytes(AVS2_HEX);
    let mut d = Driver::new(AV_CODEC_ID_AVS2);
    d.feed(&avs2);
    live_check(&ffprobe, &dir, "avs2", "avs2", &avs2, d, true, AVS2_PKTS);
    checked += 1;

    let avs3 = hex_bytes(AVS3_HEX);
    let mut d = Driver::new(AV_CODEC_ID_AVS3);
    d.feed(&avs3);
    live_check(&ffprobe, &dir, "avs3", "avs3", &avs3, d, true, AVS3_PKTS);
    checked += 1;

    // APV: the raw demuxer frames each AU with a 4-byte BE length prefix.
    let apv_file = hex_bytes(APV_HEX);
    let aus = apv_aus(&apv_file);
    let mut d = Driver::new(AV_CODEC_ID_APV);
    d.feed_chunks(&aus);
    live_check(&ffprobe, &dir, "apv", "apv", &apv_file, d, false, APV_PKTS);
    checked += 1;

    // AV1: the IVF file is complete; the parser sees the frame payloads.
    let av1_file = hex_bytes(AV1_HEX);
    let tus = ivf_frames(&av1_file);
    let mut d = Driver::new(AV_CODEC_ID_AV1);
    d.feed_chunks(&tus);
    live_check(&ffprobe, &dir, "av1", "ivf", &av1_file, d, false, AV1_PKTS);
    checked += 1;

    assert!(checked > 0, "no fixtures checked");
    eprintln!("ffprobe live oracle: {checked} fixtures checked");
}
