//! Oracle tests for `cbs_h2645` — the H.264/HEVC/VVC common Coded Bitstream
//! layer (`libavcodec/cbs_h2645.c`, FFmpeg release/9.1).
//!
//! # Oracles
//!
//! * **Embedded fixtures**: real FFmpeg 9.1 (libx264 / libx265) annex B
//!   streams, embedded as hex. Splitting them with
//!   `rustmpeg-format-core::h2645_parse` (the upstream-faithful
//!   `h2645_parse.c` port) and re-assembling through
//!   `ff_cbs_h2645_fragment_add_nals` + `ff_cbs_h2645_assemble_fragment`
//!   must reproduce the original bytes exactly (single access unit).
//! * **Live FFmpeg 9.1**: when an ffmpeg/ffprobe 9.1 binary is on PATH
//!   (binaries whose `-version` mentions "rustmpeg" are skipped), streams
//!   are generated, round-tripped and compared byte-exactly (single frame)
//!   or by decoded-frame MD5 (multi frame), and ffprobe stream info is
//!   compared before/after.
//! * **AVCC fixture**: the existing `h264_avcc_*` fixtures (libx264 AVCC
//!   extradata + length-prefixed packet) are converted to annex B through
//!   the CBS layer and decoded by real ffmpeg; the raw yuv420p output must
//!   equal `h264_avcc_ref.hex`.
//! * **Cross-checks**: the golomb readers/writers are compared against
//!   `rustmpeg-bitstream`'s independent `golomb.h` port over deterministic
//!   pseudo-random bitstreams, and
//!   `ff_h2645_unit_requires_zero_byte` against format-core's port.
//!
//! Every fixture was produced with the system FFmpeg 9.1 full build
//! (Gyan.ffmpeg, libx264/libx265), 32x32 testsrc2, 1 frame.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::field_reassign_with_default,
    clippy::format_push_string,
    clippy::similar_names,
    clippy::uninlined_format_args,
    clippy::unreadable_literal
)]

use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use rustmpeg_bitstream::golomb::{get_se_golomb_long, get_ue_golomb_long};
use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_VVC};
use rustmpeg_codecs_video::cbs_h2645::{
    CodedBitstreamContext, CodedBitstreamFragment, CodedBitstreamUnit, H2645Nal, H2645Packet,
    H2645Rbsp, ff_cbs_append_unit_data, ff_cbs_h2645_assemble_fragment,
    ff_cbs_h2645_fragment_add_nals, ff_cbs_h2645_payload_extension_present,
    ff_cbs_h2645_read_more_rbsp_data, ff_cbs_h2645_write_slice_data, ff_cbs_read_se_golomb,
    ff_cbs_read_ue_golomb, ff_cbs_write_se_golomb, ff_cbs_write_ue_golomb,
    ff_h2645_unit_requires_zero_byte, max_uint_bits,
};
use rustmpeg_format_core::h2645_parse as fc;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};

// ---------------------------------------------------------------------------
// Embedded fixtures (FFmpeg 9.1, libx264/libx265, 32x32 testsrc2, 1 frame)
// ---------------------------------------------------------------------------

const FX_H264: &str = "000000016742c00ad9096c044000000300400000030083c489920000000168cb83cb200000010605ffff6cdc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d30207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078313a3078313131206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d302063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d3020776569676874703d30206b6579696e743d323530206b6579696e745f6d696e3d31207363656e656375743d343020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d34302072633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e30300080000001658884fc4222a00c0843f010a3210000b5a814694001285e9c7e53a97c7ac57ff80e08207320e0860a65e6a43645373c75c1388bc32a31a1502f91ffe3bf6448f9185ac4a9cffec0c86dd29dae0da74fefad46906190b48bc1eaf5d270c2a11e624f57a4001e4211314074bfbff680e391d2940ddbfdf02000100a000803844208028a18000dd8dc4894289e14c2dd8c39bf403bf8b1921ff103c4f7ffe8e005f184a984690011a6d0a126672d2219caac83c1e7e087d332a809d523bfbd8c0e52551e4ddaffeec4c044036bb0a72a100010216402e990641c8ad5c316c39085bb5fb2b9fffe1860710040199400989e19d086c540e92bffd6a1a638118f584c8f57814c7b994c2a9ea3d5eb01be4191147f8b9ff7ce04e3254b6a907500fa98e91090a7cfb9c1659a055321f0ece0271f94b72d0755034f8ed86f3a3fb60820002004c000100a0a00f0f90c802591c4605466f5c1135bd0118da04ca629a21004c8b6bffd80d314a5ec05c9923f7ddd044f6e719f96be3c6f826b2df4112c96c0d73a2dae0b315ffae04ea466b0a226263a0018e10fc347910c883f9e003c400026000200510000c000080fc84065b8f8580e80cb70f0b040001e10022e08401b01c000f08011707200d88f8ffe8353c000404fd7f9e000478800048000416a204f24ab82cb051570f2c10210b70400401180e210b70700401188";
const FX_HEVC: &str = "0000000140010c01ffff01600000030090000003000003001e9598090000000142010101600000030090000003000003001ea04208596566b932bc05a02000000300200000030021000000014401c173d0890000014e0105ffffffffffffffffff252ca2de09b51747dbbb55a4fe7fc2fc4e7832363520286275696c642032313929202d20342e332b3130372d30616134313231373a5b57696e646f77735d5b4743432031362e322e305d5b3634206269745d20386269742b31306269742b3132626974202d20482e3236352f4845564320636f646563202d20436f7079726967687420323031332d3230313820286329204d756c7469636f7265776172652c20496e63202d20687474703a2f2f783236352e6f7267202d206f7074696f6e733a2063707569643d31313131303339206672616d652d746872656164733d31206e756d612d706f6f6c733d3136206e6f2d777070206e6f2d706d6f6465206e6f2d706d65206e6f2d70736e72206e6f2d7373696d206c6f672d6c6576656c3d2d312062697464657074683d3820696e7075742d6373703d31206670733d312f3120696e7075742d7265733d333278333220696e7465726c6163653d3020746f74616c2d6672616d65733d30206c6576656c2d6964633d3020686967682d746965723d31207568642d62643d30207265663d33206e6f2d616c6c6f772d6e6f6e2d636f6e666f726d616e6365207265706561742d6865616465727320616e6e657862206e6f2d617564206e6f2d656f62206e6f2d656f73206e6f2d68726420696e666f20686173683d302074656d706f72616c2d6c61796572733d30206f70656e2d676f70206d696e2d6b6579696e743d31206b6579696e743d32353020676f702d6c6f6f6b61686561643d3020626672616d65733d3420622d61646170743d3220622d707972616d696420626672616d652d626961733d302072632d6c6f6f6b61686561643d3230206c6f6f6b61686561642d736c696365733d30207363656e656375743d3430206e6f2d686973742d7363656e65637574207261646c3d30206e6f2d73706c696365206e6f2d696e7472612d72656672657368206374753d3332206d696e2d63752d73697a653d38206e6f2d72656374206e6f2d616d70206d61782d74752d73697a653d33322074752d696e7465722d64657074683d312074752d696e7472612d64657074683d31206c696d69742d74753d302072646f712d6c6576656c3d302064796e616d69632d72643d302e3030206e6f2d7373696d2d7264207369676e68696465206e6f2d74736b6970206e722d696e7472613d30206e722d696e7465723d30206e6f2d636f6e73747261696e65642d696e747261207374726f6e672d696e7472612d736d6f6f7468696e67206d61782d6d657267653d33206c696d69742d726566733d31206e6f2d6c696d69742d6d6f646573206d653d31207375626d653d32206d6572616e67653d35372074656d706f72616c2d6d7670206e6f2d6672616d652d647570206e6f2d686d652077656967687470206e6f2d77656967687462206e6f2d616e616c797a652d7372632d70696373206465626c6f636b3d303a302073616f206e6f2d73616f2d6e6f6e2d6465626c6f636b2072643d332073656c6563746976652d73616f3d34206561726c792d736b69702072736b6970206e6f2d666173742d696e747261206e6f2d74736b69702d66617374206e6f2d63752d6c6f73736c65737320622d696e747261206e6f2d73706c697472642d736b697020726470656e616c74793d30207073792d72643d322e3030207073792d72646f713d302e3030206e6f2d72642d726566696e65206e6f2d6c6f73736c65737320636271706f6666733d3020637271706f6666733d302072633d637266206372663d32382e302071636f6d703d302e3630207170737465703d342073746174732d77726974653d302073746174732d726561643d30206970726174696f3d312e3430207062726174696f3d312e33302061712d6d6f64653d322061712d737472656e6774683d312e303020637574726565207a6f6e652d636f756e743d30206e6f2d7374726963742d6362722071672d73697a653d3332206e6f2d72632d677261696e2071706d61783d36392071706d696e3d30206e6f2d636f6e73742d766276207361723d31206f7665727363616e3d3020766964656f666f726d61743d352072616e67653d3020636f6c6f727072696d3d32207472616e736665723d3220636f6c6f726d61747269783d32206368726f6d616c6f633d3020646973706c61792d77696e646f773d3020636c6c3d302c30206d696e2d6c756d613d30206d61782d6c756d613d323535206c6f67322d6d61782d706f632d6c73623d38207675692d74696d696e672d696e666f207675692d6872642d696e666f20736c696365733d31206e6f2d6f70742d71702d707073206e6f2d6f70742d7265662d6c6973742d6c656e6774682d707073206e6f2d6d756c74692d706173732d6f70742d727073207363656e656375742d626961733d302e3035206e6f2d6f70742d63752d64656c74612d7170206e6f2d61712d6d6f74696f6e206e6f2d6864723130206e6f2d68647231302d6f7074206e6f2d6468647231302d6f7074206e6f2d6964722d7265636f766572792d73656920616e616c797369732d72657573652d6c6576656c3d3020616e616c797369732d736176652d72657573652d6c6576656c3d3020616e616c797369732d6c6f61642d72657573652d6c6576656c3d30207363616c652d666163746f723d3020726566696e652d696e7472613d3020726566696e652d696e7465723d3020726566696e652d6d763d3120726566696e652d6374752d646973746f7274696f6e3d30206e6f2d6c696d69742d73616f206374752d696e666f3d30206e6f2d6c6f77706173732d64637420726566696e652d616e616c797369732d747970653d3020636f70792d7069633d31206d61782d617573697a652d666163746f723d312e30206e6f2d7365692d7564752d726177206e6f2d64796e616d69632d726566696e65206e6f2d73696e676c652d736569206e6f2d686576632d6171206e6f2d737674206e6f2d6669656c642071702d61646170746174696f6e2d72616e67653d312e3030207363656e656375742d61776172652d71703d30636f6e666f726d616e63652d77696e646f772d6f6666736574732072696768743d3020626f74746f6d3d30206465636f6465722d6d61782d726174653d30206e6f2d7662762d6c6976652d6d756c74692d70617373206e6f2d6d63737466206e6f2d73627263206e6f2d6672616d652d7263800000012801af13808bc9ce3b0a6f1306e7a4dbfa909272d7d2b85789a063530a2da477fe4327059ed27a101ba18af7cdb780e0ee872535ea2f4cb89a22b9142f000dd191e75e2e22b616f29819c9c0f967ec51ac29de02475f895afb0f5ca37ed742c7fc3ae33a131cb65b214e55a02819bbb55036f6d9fe6d71613b0cbbf001a88851b98e28ceaadafae4adcb3177a6826b891f62fd202d8a645480c0063ca423ba040fb4501b3be31f8c3914d22c9a68bf935f70143be6ee493283d2a8f16a4752bc776b10c30e23ce1973fafac95b3cfe8c7c5ec677d91e1ab25f24bffb523867bb56882e920cc67787893e6609fbb89b0a5a3240c487d740ff891339a0a5d8401da7892eddc316242ba8700404b1bd9756e4e013f7b22b1b75bcacb53bb318c518367d2f8369bad80028b043400e0a1ecad87849847959075f59278f2898097a1b979ab0a3d0e10fb7a8f87dcb0a11e35f6d46a02c2ca6842609a66b4899321473a8fb8fc7e6f6eda052cd521105986268fd6948708dcaee5de3b9f6acb1c0a068fbd0b9729815997d8b43badf18f281263b90355baf947e4130f774272f970785eef524922793c6b22a2c8d313a2926b76ef69f796b5bf9b48e8138e66b39833ca780";
const FX_H264_HIGH: &str = "000000016764000aacd9496c044000000300400000030083c48965800000000168ebe3cb22c00000010605ffffa9dc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d31207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078333a3078313133206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d3320625f707972616d69643d3220625f61646170743d3120625f626961733d30206469726563743d3120776569676874623d31206f70656e5f676f703d3020776569676874703d32206b6579696e743d323530206b6579696e745f6d696e3d31207363656e656375743d343020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d34302072633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e3030008000000165888403ffd1b76c47d777a580f5b55ceda60aaada733c818e125228f720f0e50a1915752f7f8f79516e2e5c29a72ad631f9ed19f881c4da900b8c4d8b1e2be385a9eb9c01861ce33c3035aba8cc70f4753dcd89eaede3d7215c14af39329db431ca3164adf4357366c6cde396d4ef317f8f9e9537cedae6e92b85ecc938a6cdbd1571aa098713ac869e766ddc879889ee005c46bdf838f5f46790ef6bcb711e55262d0b82d4c9940e915a572c89b2f13f6fec68c413019dc726060b6564abbcf132a63e70cb994e518ac4017ef4a55413cf271272e34e6d51b5782c79bf49151b088c65cb21d109f98f7f4e9e84a18ec7481d63a5a51024d81141b219fa9fb7abc94027f3748c8ec8d8bff21ceeb49acaa313366a3380b07a693be10fb22a27c79c15f19103bc400d18680c22426ea0a5c3ab7f3fed41ba1c9f7c733c2e2cc5106aae7911b803d7a9d779f81e61c08f20bf5bc8ab696f9b6a26b6f33aaf990b8a3d8637f91d63e024c7a281417d5d60481dc3032df67ee76743ebd56c4832092ff7253a0e025e86d913a68f106ac27520377ff7a8a71e4637006c0a2ca78b6b501fe00e17371034f6923df8913da46049fcb96e1f276a7acfba883a4638783270c04cb65ee36c8ae5595e7559bdb8569f5d0001abfcbe5d";

// Existing AVCC fixtures (libx264, 176x176 baseline, shared with oracle_h264).
const AVCC_EXTRADATA: &str = include_str!("h264_avcc_extradata.hex");
const AVCC_PKT: &str = include_str!("h264_avcc_pkt.hex");
const AVCC_REF: &str = include_str!("h264_avcc_ref.hex");

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn hex_str(b: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        write!(s, "{x:02x}").unwrap();
    }
    s
}

/// Walk PATH for a real ffmpeg/ffprobe 9.1, skipping binaries whose
/// `-version` mentions "rustmpeg" or whose version is not 9.1.
fn find_ffmpeg_bin(name: &str) -> Option<(std::path::PathBuf, String)> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for fname in [format!("{name}.exe"), name.to_string()] {
            let p = dir.join(&fname);
            if !p.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&p).arg("-version").output() else {
                continue;
            };
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            let all = format!("{stdout}{stderr}");
            if all.contains("rustmpeg") {
                continue;
            }
            let version = all.lines().next().unwrap_or("").to_string();
            if !version.contains("9.1") {
                continue;
            }
            return Some((p, version));
        }
    }
    None
}

fn scratch_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg_cbs_h2645_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Deterministic LCG (Numerical Recipes constants).
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 33) as u8).collect()
    }
}

/// C pointer identity `nal->data == nal->raw_data`: true iff the
/// `ff_h2645_extract_rbsp` fast path was taken, i.e. the raw NAL contains no
/// `00 00 03` emulation-prevention pattern (the scan stops at the first
/// `00 00 (03|01)`; a `01` truncates the NAL, so within the final NAL bytes
/// only `03` can force the slow path).
fn data_is_raw(raw: &[u8], raw_size: i32) -> bool {
    let n = raw_size.max(0) as usize;
    let n = n.min(raw.len());
    !raw[..n.saturating_sub(2)]
        .windows(3)
        .any(|w| w == [0, 0, 3])
}

fn fc_nal_to_mine(n: &fc::H2645Nal) -> H2645Nal {
    H2645Nal {
        data: n.data.clone(),
        size: n.size,
        size_bits: n.size_bits,
        raw_size: n.raw_size,
        raw_data: n.raw_data.clone(),
        data_is_raw: data_is_raw(&n.raw_data, n.raw_size),
        type_: n.type_,
        ref_idc: n.ref_idc,
        temporal_id: n.temporal_id,
        nuh_layer_id: n.nuh_layer_id,
        skipped_bytes: n.skipped_bytes,
        skipped_bytes_pos_size: n.skipped_bytes_pos_size,
        skipped_bytes_pos: n.skipped_bytes_pos.clone(),
    }
}

/// Split an annex B stream with format-core's `ff_h2645_packet_split` (the
/// upstream-faithful `h2645_parse.c` port), convert to the CBS layer's NAL
/// type, and add the NALs to a fragment. Returns the fragment and the NALs.
fn build_fragment(codec_id: i32, data: &[u8]) -> (CodedBitstreamFragment, Vec<H2645Nal>) {
    let mut fc_pkt = fc::H2645Packet::default();
    let flags = fc::H2645_FLAG_SMALL_PADDING | fc::H2645_FLAG_USE_REF;
    let ret = fc::ff_h2645_packet_split(&mut fc_pkt, data, data.len() as i32, 0, codec_id, flags);
    assert_eq!(ret, 0, "format-core ff_h2645_packet_split");
    let nals: Vec<H2645Nal> = fc_pkt.nals[..fc_pkt.nb_nals as usize]
        .iter()
        .map(fc_nal_to_mine)
        .collect();
    let packet = H2645Packet {
        nals: nals.clone(),
        rbsp: H2645Rbsp::default(),
        nb_nals: fc_pkt.nb_nals,
        nals_allocated: fc_pkt.nals_allocated,
        nal_buffer_size: fc_pkt.nal_buffer_size,
    };
    let ctx = CodedBitstreamContext::new(codec_id);
    let mut frag = CodedBitstreamFragment::default();
    frag.data_ref = Some(Arc::new(data.to_vec()));
    assert_eq!(
        ff_cbs_h2645_fragment_add_nals(&ctx, &mut frag, &packet),
        0,
        "ff_cbs_h2645_fragment_add_nals"
    );
    (frag, nals)
}

/// Full annex B round trip: split -> CBS fragment -> assemble.
fn roundtrip_annexb(codec_id: i32, data: &[u8]) -> Vec<u8> {
    let (mut frag, _) = build_fragment(codec_id, data);
    let ctx = CodedBitstreamContext::new(codec_id);
    assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
    frag.data
}

fn encode(ffmpeg: &Path, out: &Path, codec: &str, frames: i32) -> bool {
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x176:rate=1",
        "-frames:v",
        &frames.to_string(),
    ]);
    match codec {
        "h264" => {
            cmd.args(["-c:v", "libx264", "-profile:v", "baseline", "-f", "h264"]);
        }
        "h264_high" => {
            cmd.args(["-c:v", "libx264", "-profile:v", "high", "-f", "h264"]);
        }
        "hevc" => {
            cmd.args([
                "-c:v",
                "libx265",
                "-x265-params",
                "log-level=none",
                "-f",
                "hevc",
            ]);
        }
        _ => unreachable!(),
    }
    cmd.arg("-y").arg(out);
    let out = cmd.output().expect("run ffmpeg encode");
    if !out.status.success() {
        eprintln!(
            "ffmpeg encode failed (missing encoder?): {}",
            String::from_utf8_lossy(&out.stderr)
        );
        return false;
    }
    true
}

/// Decode a file to raw video planes with ffmpeg.
fn decode_rawvideo(ffmpeg: &Path, input: &Path, pix_fmt: &str) -> Vec<u8> {
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(input)
        .args(["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
        .output()
        .expect("run ffmpeg decode");
    assert!(
        out.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// Per-frame MD5 lines (the last comma-separated field of `-f framemd5`).
fn framemd5(ffmpeg: &Path, input: &Path) -> Vec<String> {
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(input)
        .args(["-f", "framemd5", "-"])
        .output()
        .expect("run ffmpeg framemd5");
    assert!(
        out.status.success(),
        "ffmpeg framemd5 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.rsplit(',').next().unwrap_or("").trim().to_string())
        .collect()
}

fn ffprobe_stream_info(ffprobe: &Path, input: &Path) -> String {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt",
            "-of",
            "csv=p=0",
        ])
        .arg(input)
        .output()
        .expect("run ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

// ---------------------------------------------------------------------------
// Golomb readers: cross-check against rustmpeg-bitstream's golomb.h port
// ---------------------------------------------------------------------------

#[test]
fn golomb_read_crosscheck_bitstream_crate() {
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    let mut rng = Lcg::new(0x1234_5678_9abc_def0);
    for iter in 0..2000u32 {
        // >= 32 bytes so both readers see the same 32-bit window.
        let n = 32 + (rng.next() as usize % 96);
        let buf = rng.bytes(n);

        let mut ue_gb = GetBitContext::init_get_bits(&buf);
        let mut ue_ref_gb = GetBitContext::init_get_bits(&buf);
        let mut ue_out = 0u32;
        let ue_ret = ff_cbs_read_ue_golomb(&ctx, &mut ue_gb, "v", None, &mut ue_out, 0, u32::MAX);
        let ue_ref = get_ue_golomb_long(&mut ue_ref_gb);
        if ue_ret != 0 {
            // Only possible when the 32-bit window is all zero (2^-32 for
            // random data): ff_cbs reports AVERROR_INVALIDDATA, the long
            // reader returns u32::MAX.
            assert_eq!(ue_ret, AVERROR_INVALIDDATA, "iter {iter} ue");
            assert_eq!(ue_ref, u32::MAX, "iter {iter} ue all-zero window");
        } else {
            assert_eq!(ue_out, ue_ref, "iter {iter} ue value");
            assert_eq!(
                ue_gb.get_bits_count(),
                ue_ref_gb.get_bits_count(),
                "iter {iter} ue consumed"
            );
        }

        let mut se_gb = GetBitContext::init_get_bits(&buf);
        let mut se_ref_gb = GetBitContext::init_get_bits(&buf);
        let mut se_out = 0i32;
        let se_ret =
            ff_cbs_read_se_golomb(&ctx, &mut se_gb, "v", None, &mut se_out, i32::MIN, i32::MAX);
        let se_ref = get_se_golomb_long(&mut se_ref_gb);
        if se_ret != 0 {
            assert_eq!(se_ret, AVERROR_INVALIDDATA, "iter {iter} se");
        } else {
            assert_eq!(se_out, se_ref, "iter {iter} se value");
            assert_eq!(
                se_gb.get_bits_count(),
                se_ref_gb.get_bits_count(),
                "iter {iter} se consumed"
            );
        }
    }
}

#[test]
fn golomb_write_read_roundtrip_random() {
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    let mut rng = Lcg::new(0xdead_beef_cafe_f00d);
    for _ in 0..500 {
        let v = rng.next() as u32;
        if v == u32::MAX {
            continue;
        }
        let mut pb = PutBitContext::new();
        assert_eq!(
            ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", None, v, 0, u32::MAX),
            0
        );
        let count = pb.put_bits_count();
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = 0u32;
        assert_eq!(
            ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX),
            0
        );
        assert_eq!(out, v, "ue roundtrip {v}");
        assert_eq!(gb.get_bits_count(), count);
    }
    for _ in 0..500 {
        let v = rng.next() as i32;
        if v == i32::MIN {
            continue;
        }
        let mut pb = PutBitContext::new();
        assert_eq!(
            ff_cbs_write_se_golomb(&ctx, &mut pb, "v", None, v, i32::MIN, i32::MAX),
            0
        );
        let count = pb.put_bits_count();
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = 0i32;
        assert_eq!(
            ff_cbs_read_se_golomb(&ctx, &mut gb, "v", None, &mut out, i32::MIN, i32::MAX),
            0
        );
        assert_eq!(out, v, "se roundtrip {v}");
        assert_eq!(gb.get_bits_count(), count);
    }
}

#[test]
fn golomb_golden_bit_patterns() {
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    // ue(v): code bits as hex (MSB-first, zero-padded to a byte).
    let ue_cases: &[(&str, u32)] = &[
        ("80", 0),
        ("40", 1),
        ("60", 2),
        ("20", 3),
        ("28", 4),
        ("10", 7),
        ("12", 8),
        ("0800", 15),
        ("0880", 16),
        ("0100", 127),
        ("008000", 255),
    ];
    for &(hx, v) in ue_cases {
        let bytes = hex_bytes(hx);
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = 0u32;
        assert_eq!(
            ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX),
            0,
            "ue {hx}"
        );
        assert_eq!(out, v, "ue {hx}");
    }
    // se(v) uses the H.264 positive-first mapping: 0, 1, -1, 2, -2, ...
    let se_cases: &[(&str, i32)] = &[
        ("80", 0),
        ("40", 1),
        ("60", -1),
        ("20", 2),
        ("28", -2),
        ("30", 3),
        ("38", -3),
    ];
    for &(hx, v) in se_cases {
        let bytes = hex_bytes(hx);
        let mut gb = GetBitContext::init_get_bits(&bytes);
        let mut out = 0i32;
        assert_eq!(
            ff_cbs_read_se_golomb(&ctx, &mut gb, "v", None, &mut out, i32::MIN, i32::MAX),
            0,
            "se {hx}"
        );
        assert_eq!(out, v, "se {hx}");
    }
}

#[test]
fn golomb_range_and_error_paths() {
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    // Out-of-range reads.
    let mut gb = GetBitContext::init_get_bits(&[0x80]);
    let mut out = 0u32;
    assert_eq!(
        ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 1, u32::MAX),
        AVERROR_INVALIDDATA
    );
    let mut gb = GetBitContext::init_get_bits(&[0x80]);
    let mut out = 0i32;
    assert_eq!(
        ff_cbs_read_se_golomb(&ctx, &mut gb, "v", None, &mut out, 1, i32::MAX),
        AVERROR_INVALIDDATA
    );
    // Out-of-range writes.
    let mut pb = PutBitContext::new();
    assert_eq!(
        ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", None, 5, 0, 4),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", None, u32::MAX, 0, u32::MAX),
        AVERROR_INVALIDDATA,
        "UINT32_MAX (C av_assert0)"
    );
    assert_eq!(
        ff_cbs_write_se_golomb(&ctx, &mut pb, "v", None, i32::MIN, i32::MIN, i32::MAX),
        AVERROR_INVALIDDATA,
        "INT32_MIN (C av_assert0)"
    );
    // Bitstream ended (empty buffer).
    let mut gb = GetBitContext::init_get_bits(&[]);
    let mut out = 0u32;
    assert_eq!(
        ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX),
        AVERROR_INVALIDDATA
    );
    // More than 31 zeroes.
    let mut gb = GetBitContext::init_get_bits(&[0u8; 8]);
    let mut out = 0u32;
    assert_eq!(
        ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX),
        AVERROR_INVALIDDATA
    );
}

// ---------------------------------------------------------------------------
// read_more_rbsp_data / payload_extension_present / max_uint_bits
// ---------------------------------------------------------------------------

#[test]
fn read_more_rbsp_data_golden() {
    // The mask MAX_UINT_BITS(bits_left - 1) excludes the MSB of the
    // remaining field: the MSB is the rbsp_stop_one_bit when at the end of
    // the RBSP.
    let cases: &[(bool, &[u8], i32, i32)] = &[
        (false, &[0x80], 0, 0),
        (false, &[0xFF], 0, 1),
        (false, &[0x80, 0x00], 0, 1),
        (false, &[0x00], 0, 0),
        (false, &[], 0, 0),
        (true, &[0x80], 1, 0),
        (true, &[0xC0], 1, 0),
        (true, &[0xE0], 1, 1),
        (true, &[0x80, 0x80], 1, 1),
    ];
    for &(pre, buf, skip, exp) in cases {
        let mut gb = GetBitContext::init_get_bits(buf);
        if pre {
            gb.skip_bits(skip);
        }
        assert_eq!(
            ff_cbs_h2645_read_more_rbsp_data(&gb),
            exp,
            "buf {:02x?} skip {skip}",
            buf
        );
    }
}

#[test]
fn payload_extension_present_golden() {
    let gb = GetBitContext::init_get_bits(&[0x00]);
    assert_eq!(ff_cbs_h2645_payload_extension_present(&gb, 1, 0), 1);
    let mut gb = GetBitContext::init_get_bits(&[0x80]);
    gb.skip_bits(1);
    assert_eq!(ff_cbs_h2645_payload_extension_present(&gb, 1, 1), 0);
    let mut gb = GetBitContext::init_get_bits(&[0xE0]);
    gb.skip_bits(1);
    assert_eq!(ff_cbs_h2645_payload_extension_present(&gb, 1, 1), 1);
    let gb = GetBitContext::init_get_bits(&[]);
    assert_eq!(ff_cbs_h2645_payload_extension_present(&gb, 0, 0), 0);
    let mut gb = GetBitContext::init_get_bits(&[0xFF, 0xFF]);
    gb.skip_bits(9);
    assert_eq!(ff_cbs_h2645_payload_extension_present(&gb, 2, 9), 1);
    // uint32_t wraparound of payload_size * 8 - cur_pos
    let gb = GetBitContext::init_get_bits(&[0x80]);
    assert_eq!(
        ff_cbs_h2645_payload_extension_present(&gb, 0x2000_0000, 0),
        0
    );
}

#[test]
fn max_uint_bits_edges() {
    assert_eq!(max_uint_bits(0), 0);
    assert_eq!(max_uint_bits(-1), 0);
    assert_eq!(max_uint_bits(1), 1);
    assert_eq!(max_uint_bits(2), 3);
    assert_eq!(max_uint_bits(31), 0x7FFF_FFFF);
    assert_eq!(max_uint_bits(32), 0xFFFF_FFFF);
    assert_eq!(max_uint_bits(63), 0x7FFF_FFFF_FFFF_FFFF);
    assert_eq!(max_uint_bits(64), u64::MAX);
    assert_eq!(max_uint_bits(65), u64::MAX);
}

// ---------------------------------------------------------------------------
// ff_h2645_unit_requires_zero_byte: cross-check against format-core
// ---------------------------------------------------------------------------

#[test]
fn unit_requires_zero_byte_crosscheck_format_core() {
    let codecs = [
        AV_CODEC_ID_H264,
        AV_CODEC_ID_HEVC,
        AV_CODEC_ID_VVC,
        AV_CODEC_ID_H264 + 1000,
    ];
    for &codec in &codecs {
        for t in 0..64u32 {
            for idx in 0..4i32 {
                let mine = ff_h2645_unit_requires_zero_byte(codec, t, idx);
                let theirs = fc::ff_h2645_unit_requires_zero_byte(codec, t, idx);
                assert_eq!(mine, theirs, "codec {codec} type {t} index {idx}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// assemble_fragment: emulation prevention edge cases
// ---------------------------------------------------------------------------

#[test]
fn assemble_fragment_emulation_prevention_edges() {
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    // (unit data, expected assembled bytes incl. the index-0 start code)
    let cases: &[(&[u8], &str)] = &[
        (&[0x00, 0x00, 0x00], "0000000100000300"),
        (&[0x00, 0x00, 0x01], "0000000100000301"),
        (&[0x00, 0x00, 0x02], "0000000100000302"),
        (&[0x00, 0x00, 0x03], "0000000100000303"),
        (&[0x00, 0x00, 0x04], "00000001000004"),
        (&[0x00, 0x00, 0x00, 0x00], "000000010000030000"),
        (
            &[0x00, 0x00, 0x01, 0x00, 0x00, 0x00],
            "000000010000030100000300",
        ),
        (&[0x00, 0x01, 0x00, 0x00, 0x02], "00000001000100000302"),
        (
            &[0x00; 100],
            "000000010000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000030000",
        ),
    ];
    for &(data, exp) in cases {
        let mut frag = CodedBitstreamFragment::default();
        frag.units.push(CodedBitstreamUnit {
            type_: 1,
            data: data.to_vec(),
            data_size: data.len(),
            ..Default::default()
        });
        frag.nb_units = 1;
        frag.nb_units_allocated = 1;
        assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
        assert_eq!(hex_str(&frag.data), exp, "data {}", hex_str(data));
    }
}

#[test]
fn assemble_fragment_multi_unit_start_codes() {
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    let mut frag = CodedBitstreamFragment::default();
    // H.264: index 0 -> 4-byte; SPS/PPS -> 4-byte; others 3-byte.
    for &(t, ref d) in &[
        (7u32, vec![0x67u8, 0x01]),
        (8, vec![0x68, 0xEE]),
        (5, vec![0x65, 0x88]),
        (1, vec![0x41, 0x9A]),
    ] {
        frag.units.push(CodedBitstreamUnit {
            type_: t,
            data: d.clone(),
            data_size: 2,
            ..Default::default()
        });
    }
    frag.nb_units = 4;
    frag.nb_units_allocated = 4;
    assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
    assert_eq!(
        frag.data,
        hex_bytes("000000016701 0000000168ee 0000016588 000001419a")
    );
    assert_eq!(frag.data_size, 4 + 2 + 4 + 2 + 3 + 2 + 3 + 2);
}

// ---------------------------------------------------------------------------
// ff_cbs_append_unit_data (cbs.c)
// ---------------------------------------------------------------------------

#[test]
fn append_unit_data_inserts_and_refs() {
    let mut frag = CodedBitstreamFragment::default();
    let a: Arc<Vec<u8>> = Arc::new(vec![1u8]);
    assert_eq!(
        ff_cbs_append_unit_data(&mut frag, 1, vec![0xAA], 1, Some(a.clone())),
        0
    );
    assert_eq!(
        ff_cbs_append_unit_data(&mut frag, 2, vec![0xBB, 0xCC], 2, None),
        0
    );
    assert_eq!(frag.nb_units, 2);
    assert_eq!(frag.nb_units_allocated, 2);
    assert_eq!(frag.units[0].type_, 1);
    assert_eq!(frag.units[1].type_, 2);
    assert_eq!(
        frag.units[0].data_ref.as_ref().map(Arc::as_ptr),
        Some(Arc::as_ptr(&a))
    );
    assert!(frag.units[1].data_ref.is_none());
    // data_size may be smaller than data.len() (C pointer aliasing model).
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(
        ff_cbs_append_unit_data(&mut frag, 1, vec![0xAA, 0x00, 0x00], 1, None),
        0
    );
    assert_eq!(frag.units[0].data, vec![0xAA, 0x00, 0x00]);
    assert_eq!(frag.units[0].data_size, 1);
}

// ---------------------------------------------------------------------------
// write_slice_data: integration goldens
// ---------------------------------------------------------------------------

#[test]
fn write_slice_data_integration_golden() {
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    let cases: &[(&[u8], usize, i32, i32, &str)] = &[
        // (data, data_size, data_bit_start, header_bits, expected bytes)
        (&[0xAB, 0xCD, 0xEF], 3, 3, 0, "5e6f78"),
        (&[0xA8], 1, 3, 0, "40"),
        // 3 header bits + 5 partial bits = byte aligned -> memcpy path.
        (&[0x07, 0xAB, 0xCD], 3, 3, 3, "07abcd"),
        // Same data, fresh writer -> unaligned path.
        (&[0x07, 0xAB, 0xCD], 3, 3, 0, "3d5e68"),
        (
            &[0x00, 0x11, 0x22, 0x33, 0x44, 0x55],
            6,
            3,
            0,
            "0089119a22a8",
        ),
        (&[0x55], 1, 0, 0, "55"),
        (&[0x10], 1, 0, 0, "10"),
        (&[0x01, 0x80], 2, 7, 0, "c0"),
    ];
    for &(data, data_size, bs, header_bits, exp) in cases {
        let mut pb = PutBitContext::new();
        if header_bits > 0 {
            pb.put_bits(header_bits, 0);
        }
        assert_eq!(
            ff_cbs_h2645_write_slice_data(&ctx, &mut pb, data, data_size, bs),
            0,
            "data {} bs {bs}",
            hex_str(data)
        );
        pb.flush_put_bits();
        assert_eq!(
            hex_str(pb.output()),
            exp,
            "data {} bs {bs} header {header_bits}",
            hex_str(data)
        );
    }
}

// ---------------------------------------------------------------------------
// Embedded fixture round trips (byte exact, single access unit)
// ---------------------------------------------------------------------------

#[test]
fn h264_fixture_roundtrip_byte_exact() {
    let data = hex_bytes(FX_H264);
    let (frag, nals) = build_fragment(AV_CODEC_ID_H264, &data);
    // SPS(7) PPS(8) SEI(6) IDR(5); the SPS/SEI/IDR carry emulation
    // prevention bytes -> data_is_raw == false; the PPS is raw.
    assert_eq!(nals.len(), 4);
    let types: Vec<i32> = nals.iter().map(|n| n.type_).collect();
    assert_eq!(types, vec![7, 8, 6, 5]);
    assert!(!nals[0].data_is_raw, "SPS has emulation prevention");
    assert!(nals[1].data_is_raw, "PPS is raw");
    assert_eq!(frag.nb_units, 4);
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    let mut frag = frag;
    assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
    assert_eq!(
        frag.data, data,
        "H.264 baseline single-AU roundtrip must be byte exact"
    );
}

#[test]
fn hevc_fixture_roundtrip_byte_exact() {
    let data = hex_bytes(FX_HEVC);
    let (frag, nals) = build_fragment(AV_CODEC_ID_HEVC, &data);
    // VPS(32) SPS(33) PPS(34) SEI_PREFIX(39) IDR_N_LP(20).
    assert_eq!(nals.len(), 5);
    let types: Vec<i32> = nals.iter().map(|n| n.type_).collect();
    assert_eq!(types, vec![32, 33, 34, 39, 20]);
    assert_eq!(frag.nb_units, 5);
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_HEVC);
    let mut frag = frag;
    assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
    assert_eq!(
        frag.data, data,
        "HEVC single-AU roundtrip must be byte exact"
    );
}

#[test]
fn h264_high_fixture_roundtrip_byte_exact() {
    let data = hex_bytes(FX_H264_HIGH);
    let rt = roundtrip_annexb(AV_CODEC_ID_H264, &data);
    assert_eq!(
        rt, data,
        "H.264 high profile (CABAC) single-AU roundtrip must be byte exact"
    );
}

// ---------------------------------------------------------------------------
// AVCC fixture: extradata + length-prefixed packet -> annex B -> ffmpeg
// ---------------------------------------------------------------------------

#[test]
fn avcc_fixture_cbs_roundtrip_decodes() {
    let Some((ffmpeg, version)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("ffmpeg 9.1 not found on PATH; skipping AVCC decode oracle");
        return;
    };
    eprintln!("oracle ffmpeg: {version}");

    let extradata = hex_bytes(AVCC_EXTRADATA);
    let pkt = hex_bytes(AVCC_PKT);
    let reference = hex_bytes(AVCC_REF);

    // cbs_h264_split_fragment's AVCC header path (mirrored test-side):
    // version, 3 bytes, lengthSizeMinusOne, SPS array, PPS array. The SPS
    // and PPS arrays are always split with a 16-bit length prefix,
    // whatever avcC declares for packets (exactly like cbs_h264.c).
    assert_eq!(extradata[0], 1, "avcC version");
    let nal_length_size = (extradata[4] & 3) + 1;
    let num_sps = extradata[5] & 0x1f;
    let mut pos = 6usize;
    let sps_start = pos;
    for _ in 0..num_sps {
        let len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
        pos += 2 + len;
    }
    let sps_end = pos;
    let num_pps = extradata[pos];
    pos += 1;
    let pps_start = pos;
    for _ in 0..num_pps {
        let len = u16::from_be_bytes([extradata[pos], extradata[pos + 1]]) as usize;
        pos += 2 + len;
    }
    let pps_end = pos;

    let mut sps_pkt = fc::H2645Packet::default();
    let ret = fc::ff_h2645_packet_split(
        &mut sps_pkt,
        &extradata[sps_start..sps_end],
        (sps_end - sps_start) as i32,
        2,
        AV_CODEC_ID_H264,
        fc::H2645_FLAG_IS_NALFF | fc::H2645_FLAG_SMALL_PADDING,
    );
    assert_eq!(ret, 0, "avcC SPS array split");
    let mut pps_pkt = fc::H2645Packet::default();
    let ret = fc::ff_h2645_packet_split(
        &mut pps_pkt,
        &extradata[pps_start..pps_end],
        (pps_end - pps_start) as i32,
        2,
        AV_CODEC_ID_H264,
        fc::H2645_FLAG_IS_NALFF | fc::H2645_FLAG_SMALL_PADDING,
    );
    assert_eq!(ret, 0, "avcC PPS array split");
    let mut data_pkt = fc::H2645Packet::default();
    let ret = fc::ff_h2645_packet_split(
        &mut data_pkt,
        &pkt,
        pkt.len() as i32,
        nal_length_size as i32,
        AV_CODEC_ID_H264,
        fc::H2645_FLAG_IS_NALFF | fc::H2645_FLAG_SMALL_PADDING,
    );
    assert_eq!(ret, 0, "AVCC packet split");

    let mut nals: Vec<H2645Nal> = Vec::new();
    for p in [&sps_pkt, &pps_pkt, &data_pkt] {
        for n in &p.nals[..p.nb_nals as usize] {
            nals.push(fc_nal_to_mine(n));
        }
    }
    let nb_nals = nals.len() as i32;
    let packet = H2645Packet {
        nals,
        rbsp: H2645Rbsp::default(),
        nb_nals,
        nals_allocated: nb_nals,
        nal_buffer_size: 0,
    };
    let ctx = CodedBitstreamContext::new(AV_CODEC_ID_H264);
    let mut frag = CodedBitstreamFragment::default();
    frag.data_ref = Some(Arc::new(extradata.clone()));
    assert_eq!(ff_cbs_h2645_fragment_add_nals(&ctx, &mut frag, &packet), 0);
    assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);

    // The assembled annex B stream must start with SPS/PPS (4-byte start
    // codes) followed by the slice NALs (3-byte start codes).
    assert_eq!(&frag.data[..4], &[0x00, 0x00, 0x00, 0x01]);
    assert_eq!(frag.data[4], 0x67, "SPS NAL header");

    let dir = scratch_dir();
    let assembled = dir.join("avcc_assembled.h264");
    std::fs::write(&assembled, &frag.data).expect("write assembled stream");
    let raw = decode_rawvideo(&ffmpeg, &assembled, "yuv420p");
    assert_eq!(
        raw, reference,
        "ffmpeg decode of the CBS-assembled annex B stream must equal h264_avcc_ref.hex"
    );
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 oracles
// ---------------------------------------------------------------------------

#[test]
fn ffmpeg_live_h264_byte_exact() {
    let Some((ffmpeg, version)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("ffmpeg 9.1 not found on PATH; skipping live H.264 oracle");
        return;
    };
    eprintln!("oracle ffmpeg: {version}");
    let dir = scratch_dir();
    for (name, codec) in [("h264_base", "h264"), ("h264_high", "h264_high")] {
        let orig = dir.join(format!("{name}.h264"));
        if !encode(&ffmpeg, &orig, codec, 1) {
            eprintln!("skipping {name}: encoder unavailable");
            continue;
        }
        let data = std::fs::read(&orig).expect("read encoded stream");
        let rt = roundtrip_annexb(AV_CODEC_ID_H264, &data);
        assert_eq!(rt, data, "{name} single-frame roundtrip must be byte exact");
        // The round-tripped stream must decode to the same frame.
        let rt_path = dir.join(format!("{name}_rt.h264"));
        std::fs::write(&rt_path, &rt).expect("write roundtripped stream");
        let a = decode_rawvideo(&ffmpeg, &orig, "yuv420p");
        let b = decode_rawvideo(&ffmpeg, &rt_path, "yuv420p");
        assert_eq!(a, b, "{name} decoded planes must match");
    }
}

#[test]
fn ffmpeg_live_hevc_byte_exact() {
    let Some((ffmpeg, version)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("ffmpeg 9.1 not found on PATH; skipping live HEVC oracle");
        return;
    };
    eprintln!("oracle ffmpeg: {version}");
    let dir = scratch_dir();
    let orig = dir.join("hevc.h264");
    if !encode(&ffmpeg, &orig, "hevc", 1) {
        eprintln!("skipping HEVC: encoder unavailable");
        return;
    }
    let data = std::fs::read(&orig).expect("read encoded stream");
    let rt = roundtrip_annexb(AV_CODEC_ID_HEVC, &data);
    assert_eq!(rt, data, "HEVC single-frame roundtrip must be byte exact");
}

#[test]
fn ffmpeg_live_decode_equivalence_multi_frame() {
    let Some((ffmpeg, version)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("ffmpeg 9.1 not found on PATH; skipping live multi-frame oracle");
        return;
    };
    eprintln!("oracle ffmpeg: {version}");
    let dir = scratch_dir();
    // Multi-AU files: the CBS zero_byte rule treats the whole file as one
    // fragment, so the per-AU 4-byte start codes of the encoder are
    // normalised to 3 bytes; the stream must still decode identically.
    for (name, codec, id) in [
        ("h264_5f", "h264", AV_CODEC_ID_H264),
        ("hevc_5f", "hevc", AV_CODEC_ID_HEVC),
    ] {
        let orig = dir.join(format!("{name}.bin"));
        if !encode(&ffmpeg, &orig, codec, 5) {
            eprintln!("skipping {name}: encoder unavailable");
            continue;
        }
        let data = std::fs::read(&orig).expect("read encoded stream");
        let rt = roundtrip_annexb(id, &data);
        let rt_path = dir.join(format!("{name}_rt.bin"));
        std::fs::write(&rt_path, &rt).expect("write roundtripped stream");
        let a = framemd5(&ffmpeg, &orig);
        let b = framemd5(&ffmpeg, &rt_path);
        assert!(!a.is_empty(), "{name}: no frames decoded");
        assert_eq!(a, b, "{name} decoded frame MD5s must match");
    }
}

#[test]
fn ffprobe_live_stream_info() {
    let Some((ffmpeg, _)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("ffmpeg 9.1 not found on PATH; skipping ffprobe oracle");
        return;
    };
    let Some((ffprobe, version)) = find_ffmpeg_bin("ffprobe") else {
        eprintln!("ffprobe 9.1 not found on PATH; skipping ffprobe oracle");
        return;
    };
    eprintln!("oracle ffprobe: {version}");
    let dir = scratch_dir();
    for (name, codec, id) in [
        ("h264_base", "h264", AV_CODEC_ID_H264),
        ("h264_high", "h264_high", AV_CODEC_ID_H264),
        ("hevc", "hevc", AV_CODEC_ID_HEVC),
    ] {
        let orig = dir.join(format!("{name}_probe.bin"));
        if !encode(&ffmpeg, &orig, codec, 1) {
            eprintln!("skipping {name}: encoder unavailable");
            continue;
        }
        let data = std::fs::read(&orig).expect("read encoded stream");
        let rt = roundtrip_annexb(id, &data);
        let rt_path = dir.join(format!("{name}_probe_rt.bin"));
        std::fs::write(&rt_path, &rt).expect("write roundtripped stream");
        let a = ffprobe_stream_info(&ffprobe, &orig);
        let b = ffprobe_stream_info(&ffprobe, &rt_path);
        assert_eq!(a, b, "{name} ffprobe stream info must match");
        assert!(!a.is_empty(), "{name}: empty ffprobe output");
    }
}

// ---------------------------------------------------------------------------
// Error-code constants sanity (AVERROR(ENOSPC)/AVERROR(ENOMEM) are not
// exercised by the growable-writer port but must keep their C values).
// ---------------------------------------------------------------------------

#[test]
fn av_error_constants() {
    // POSIX ENOSPC = 28, ENOMEM = 12 on Windows and Linux.
    assert_eq!(
        rustmpeg_codecs_video::cbs_h2645::AVERROR_ENOSPC,
        averror(28)
    );
    assert_eq!(
        rustmpeg_codecs_video::cbs_h2645::AVERROR_ENOMEM,
        averror(12)
    );
    assert_eq!(
        AVERROR_INVALIDDATA,
        rustmpeg_util::error::fferrtag(b'I', b'N', b'D', b'A')
    );
}
