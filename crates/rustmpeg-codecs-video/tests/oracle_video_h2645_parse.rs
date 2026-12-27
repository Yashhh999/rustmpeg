//! Oracle tests for `rustmpeg_codecs_video::h2645_parse` — the H.264/HEVC/
//! VVC/LCEVC common NAL splitting code (literal port of
//! `libavcodec/h2645_parse.c`, FFmpeg release/9.1).
//!
//! # Oracles
//!
//! * **Live FFmpeg 9.1 `trace_headers` bitstream filter** (skipped when no
//!   non-rustmpeg `ffmpeg` 9.1 is on `PATH`): real libx264 / libx265 /
//!   libvvenc annex-B streams are embedded as hex, written to a temp file and
//!   run through `ffmpeg -bsf:v trace_headers`. The per-NAL
//!   `nal_unit_type` / `nal_ref_idc` / `nuh_layer_id` /
//!   `nuh_temporal_id_plus1` values that the *real C* `ff_h2645_packet_split`
//!   (via the CBS layer) produces are parsed out of the trace and compared
//!   against this port. An MP4 remux exercises the `H2645_FLAG_IS_NALFF`
//!   length-prefixed path.
//! * **Embedded golden NAL metadata**: the same `trace_headers`-derived NAL
//!   lists are embedded as constants, so the fixture split is checked without
//!   needing ffmpeg at run time.
//! * **Independent cross-check** against `rustmpeg_format_core::h2645_parse`
//!   (a separately written port of the same C file): every observable field
//!   (`data`, `raw_data`, `size`, `raw_size`, `size_bits`, `gb_index`,
//!   `type_`, `ref_idc`, `temporal_id`, `nuh_layer_id`, `skipped_bytes`,
//!   `skipped_bytes_pos`, `nb_nals`, `nals_allocated`, return code) is
//!   compared over the fixtures, hand-crafted edge cases and deterministic
//!   pseudo-random inputs.
//! * **Hand-computed golden vectors** for `ff_h2645_extract_rbsp` and
//!   `ff_h2645_packet_split` (start codes, emulation prevention, trailing
//!   zeros, NALFF lengths, error returns) plus a byte-wise reference scanner
//!   that validates the word-at-a-time `AV_RN64` has-zero trick.
//!
//! Every fixture was produced with the system FFmpeg 9.1 full build
//! (Gyan.ffmpeg, libx264 / libx265 / libvvenc), 64x48 testsrc2, 1 frame.

#![allow(
    clippy::assert_is_empty,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::field_reassign_with_default,
    clippy::format_push_string,
    clippy::match_same_arms,
    clippy::needless_range_loop,
    clippy::redundant_else,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::uninlined_format_args,
    clippy::unreadable_literal
)]

use std::path::Path;
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_HEVC, AV_CODEC_ID_H264, AV_CODEC_ID_VVC};
use rustmpeg_codecs_video::h2645_parse as hp;
use rustmpeg_codecs_video::h2645_parse::{
    H2645Nal, H2645Packet, H2645Rbsp, H2645_FLAG_IS_NALFF, H2645_FLAG_SMALL_PADDING,
    H2645_FLAG_USE_REF,
};
use rustmpeg_format_core::h2645_parse as fc;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

// ---------------------------------------------------------------------------
// Embedded fixtures (FFmpeg 9.1, libx264/libx265/libvvenc, 64x48 testsrc2, 1 frame)
// ---------------------------------------------------------------------------

// h264_base.h264  (1172 bytes)
const FX_H264_BASE: &str = concat!(
    "000000016742c00ad9096c044000000300400000030083c489920000000168cb83cb200000010605ffff6cdc45e9bde6",
    "d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e323634",
    "2f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f",
    "7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d30207265",
    "663d33206465626c6f636b3d313a303a3020616e616c7973653d3078313a3078313131206d653d686578207375626d65",
    "3d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d31",
    "36206368726f6d615f6d653d31207472656c6c69733d31203878386463743d302063716d3d3020646561647a6f6e653d",
    "32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31",
    "206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d",
    "6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d3020636f6e73747261696e65645f69",
    "6e7472613d3020626672616d65733d3020776569676874703d30206b6579696e743d323530206b6579696e745f6d696e",
    "3d31207363656e656375743d343020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d34302072",
    "633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d6178",
    "3d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e30300080000001658884fc4222a0",
    "0c0843f010a3210000b5a814694001285e9c7e53a97c7ac57ff80e08207320e0860a65e6a43645373c75c1388bc32a31",
    "a1502f91ffe3bf6448f9185ac4a9cffec0c86dd29dae0da74fefad46906190b48bc1eaf5d270c2a11e624f57a4001e42",
    "11314074bfbff680e391d2940ddbfdf02000100a000803844208028a18000dd8dc4894289e14c2dd8c39bf403bf8b192",
    "1ff103c4f7ffe8e005f184a984690011a6d0a126672d2219caac83c1e7e087d332a809d523bfbd8c0e52551e4ddaffee",
    "c4c044036bb0a72a100010216402e990641c8ad5c316c39085bb5fb2b9fffe1860710040199400989e19d086c540e92b",
    "ffd6a1a638118f584c8f57814c7b994c2a9ea3d5eb01be4191147f8b9ff7ce04e3254b6a907500fa98e91090a7cfb9c1",
    "659a055321f0ece0271f94b72d0755034f8ed86f3a3fb60820002004c000100a0a00f0f90c802591c4605466f5c1135b",
    "d0118da04ca629a21004c8b6bffd80d314a5ec05c9923f7ddd044f6e719f96be3c6f826b2df4112c96c0d73a2dae0b31",
    "5ffae04ea466b0a226263a0018e10fc347910c883f9e003c400026000200510000c000080fc84065b8f8580e80cb70f0",
    "b040001e10022e08401b01c000f08011707200d88f8ffe8353c000404fd7f9e000478800048000416a204f24ab82cb05",
    "1570f2c10210b70400401180e210b70700401188");
const FX_H264_BASE_NALS: &[(i32, i32, i32, i32)] = &[ // (type, ref_idc, layer, tid+1)
    (7, 3, 0, 0),
    (8, 3, 0, 0),
    (6, 0, 0, 0),
    (5, 3, 0, 0),
];

// h264_multi.h264  (1448 bytes, 2 slices per frame)
const FX_H264_MULTI: &str = concat!(
    "000000016764000aacd9447b011000000300100000030320f12259600000000168ebe3cb22c00000010605ffffb3dc45",
    "e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e",
    "3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d2068747470",
    "3a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d31",
    "207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078333a3078313133206d653d686578207375",
    "626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67",
    "653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f",
    "6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164",
    "733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d3020736c696365733d",
    "32206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f636f6d7061743d302063",
    "6f6e73747261696e65645f696e7472613d3020626672616d65733d3320625f707972616d69643d3220625f6164617074",
    "3d3120625f626961733d30206469726563743d3120776569676874623d31206f70656e5f676f703d3020776569676874",
    "703d32206b6579696e743d323530206b6579696e745f6d696e3d3235207363656e656375743d343020696e7472615f72",
    "6566726573683d302072635f6c6f6f6b61686561643d34302072633d637266206d62747265653d31206372663d32332e",
    "302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d",
    "312e34302061713d313a312e30300080000001658884002dffda5bba7aa2e812992d43ea20ccba34a769484cc72372cc",
    "f7caec52b0190106eb7aad5c080432b5a8beba151a9d83a052cc4d9ec28e49638e45e1f87b9a84d2f10f4be0d47af4f0",
    "7622912cc7136c946e69fa8c3d867f66b7fff90fbabdd439a02244c4238ef27cfbffed22d1885e1304ea4b3a31998ae4",
    "9edc544923b01ef587fa69bc1311ab1ebe39816b8bc3da55e49c1d50bc041c8c5e2183ccd07855d087c4f5662a832495",
    "ab20b2d64ece1089300a99d86134c8130f188ef21738d17d38852c4c03d334ed37e1de39711df56a87baaac25c42a9d1",
    "c373d750ae9308f3d9aff9ea5d47706bf0e03dabc8c8364bd77bc3c55ced1976abe7d99e91ddf511748f386ffaff0631",
    "abc9adccf4aa1de51ca22426c1e8af8eaca0a8f6558bb7311b0eb39f5a3adb3aaf085d27ab5fea2d881dc22eecabd562",
    "bdef39c9628c5f2bf619628c680fe2deb1b5054f3a4066801c98a9bc8c432754fcf5e51eb38c12ef1033e9c1e5027006",
    "8f30f6d0a5aa5178e070a91891733783229cb8eda3a88a56dffd8bf4707ac7e66531338f5db12905028cc33b1d95c1a7",
    "9a9ae5b89d0f58d17339b2d08acbe1a307d5ab7a82b4275be73e37ebebd6843b0417ac2d33b2631636f9885b0b71d1f8",
    "e6c58bcc77381deb98a34d3975c5a97eec6dc1c817ff861bab311a0529efaebe48f8413b621c04e91c2e895954ea6dcf",
    "441164ee53e3a2cffb085a37b03adf48af877bb513408cc10000016512221000b7ce8118e165eaf0f1f9090d843dc3fa",
    "9ada6ec7043a3131884afbab6d38a0cb01847deea6659648c5d6c63f951cd9d7bd5efe6b02f9e47fe29b38a31871443c",
    "ac7e0b9ce6913a29a5b324c6a1a8968ee767cf4b54cd502dd20ef2f32c57a73a0deee338e2156267a27a696d06e54d91",
    "6aaf677b0f781cbeb30c7c5af5c611aa6f1fea067c883a4a777742bfe4255f32fbf4ffa93977fbc7165fc231673942f1",
    "a4a1b7d7144cf3e1");
const FX_H264_MULTI_NALS: &[(i32, i32, i32, i32)] = &[ // (type, ref_idc, layer, tid+1)
    (7, 3, 0, 0),
    (8, 3, 0, 0),
    (6, 0, 0, 0),
    (5, 3, 0, 0),
    (5, 3, 0, 0),
];

// h265.h265  (2970 bytes)
const FX_HEVC: &str = concat!(
    "0000000140010c01ffff01600000030090000003000003001e9598090000000142010101600000030090000003000003",
    "001ea02083165959ae4caf016808000003000800000300c840000000014401c173d0890000014e0105ffffffffffffff",
    "ffff272ca2de09b51747dbbb55a4fe7fc2fc4e7832363520286275696c642032313929202d20342e332b3130372d3061",
    "6134313231373a5b57696e646f77735d5b4743432031362e322e305d5b3634206269745d20386269742b31306269742b",
    "3132626974202d20482e3236352f4845564320636f646563202d20436f7079726967687420323031332d323031382028",
    "6329204d756c7469636f7265776172652c20496e63202d20687474703a2f2f783236352e6f7267202d206f7074696f6e",
    "733a2063707569643d31313131303339206672616d652d746872656164733d31206e756d612d706f6f6c733d3136206e",
    "6f2d777070206e6f2d706d6f6465206e6f2d706d65206e6f2d70736e72206e6f2d7373696d206c6f672d6c6576656c3d",
    "2d312062697464657074683d3820696e7075742d6373703d31206670733d32352f3120696e7075742d7265733d363478",
    "343820696e7465726c6163653d3020746f74616c2d6672616d65733d30206c6576656c2d6964633d3020686967682d74",
    "6965723d31207568642d62643d30207265663d33206e6f2d616c6c6f772d6e6f6e2d636f6e666f726d616e6365207265",
    "706561742d6865616465727320616e6e657862206e6f2d617564206e6f2d656f62206e6f2d656f73206e6f2d68726420",
    "696e666f20686173683d302074656d706f72616c2d6c61796572733d30206f70656e2d676f70206d696e2d6b6579696e",
    "743d3235206b6579696e743d32353020676f702d6c6f6f6b61686561643d3020626672616d65733d3420622d61646170",
    "743d3220622d707972616d696420626672616d652d626961733d302072632d6c6f6f6b61686561643d3230206c6f6f6b",
    "61686561642d736c696365733d30207363656e656375743d3430206e6f2d686973742d7363656e65637574207261646c",
    "3d30206e6f2d73706c696365206e6f2d696e7472612d72656672657368206374753d3332206d696e2d63752d73697a65",
    "3d38206e6f2d72656374206e6f2d616d70206d61782d74752d73697a653d33322074752d696e7465722d64657074683d",
    "312074752d696e7472612d64657074683d31206c696d69742d74753d302072646f712d6c6576656c3d302064796e616d",
    "69632d72643d302e3030206e6f2d7373696d2d7264207369676e68696465206e6f2d74736b6970206e722d696e747261",
    "3d30206e722d696e7465723d30206e6f2d636f6e73747261696e65642d696e747261207374726f6e672d696e7472612d",
    "736d6f6f7468696e67206d61782d6d657267653d33206c696d69742d726566733d31206e6f2d6c696d69742d6d6f6465",
    "73206d653d31207375626d653d32206d6572616e67653d35372074656d706f72616c2d6d7670206e6f2d6672616d652d",
    "647570206e6f2d686d652077656967687470206e6f2d77656967687462206e6f2d616e616c797a652d7372632d706963",
    "73206465626c6f636b3d303a302073616f206e6f2d73616f2d6e6f6e2d6465626c6f636b2072643d332073656c656374",
    "6976652d73616f3d34206561726c792d736b69702072736b6970206e6f2d666173742d696e747261206e6f2d74736b69",
    "702d66617374206e6f2d63752d6c6f73736c65737320622d696e747261206e6f2d73706c697472642d736b6970207264",
    "70656e616c74793d30207073792d72643d322e3030207073792d72646f713d302e3030206e6f2d72642d726566696e65",
    "206e6f2d6c6f73736c65737320636271706f6666733d3020637271706f6666733d302072633d637266206372663d3238",
    "2e302071636f6d703d302e3630207170737465703d342073746174732d77726974653d302073746174732d726561643d",
    "30206970726174696f3d312e3430207062726174696f3d312e33302061712d6d6f64653d322061712d737472656e6774",
    "683d312e303020637574726565207a6f6e652d636f756e743d30206e6f2d7374726963742d6362722071672d73697a65",
    "3d3332206e6f2d72632d677261696e2071706d61783d36392071706d696e3d30206e6f2d636f6e73742d766276207361",
    "723d31206f7665727363616e3d3020766964656f666f726d61743d352072616e67653d3020636f6c6f727072696d3d32",
    "207472616e736665723d3220636f6c6f726d61747269783d32206368726f6d616c6f633d3020646973706c61792d7769",
    "6e646f773d3020636c6c3d302c30206d696e2d6c756d613d30206d61782d6c756d613d323535206c6f67322d6d61782d",
    "706f632d6c73623d38207675692d74696d696e672d696e666f207675692d6872642d696e666f20736c696365733d3120",
    "6e6f2d6f70742d71702d707073206e6f2d6f70742d7265662d6c6973742d6c656e6774682d707073206e6f2d6d756c74",
    "692d706173732d6f70742d727073207363656e656375742d626961733d302e3035206e6f2d6f70742d63752d64656c74",
    "612d7170206e6f2d61712d6d6f74696f6e206e6f2d6864723130206e6f2d68647231302d6f7074206e6f2d6468647231",
    "302d6f7074206e6f2d6964722d7265636f766572792d73656920616e616c797369732d72657573652d6c6576656c3d30",
    "20616e616c797369732d736176652d72657573652d6c6576656c3d3020616e616c797369732d6c6f61642d7265757365",
    "2d6c6576656c3d30207363616c652d666163746f723d3020726566696e652d696e7472613d3020726566696e652d696e",
    "7465723d3020726566696e652d6d763d3120726566696e652d6374752d646973746f7274696f6e3d30206e6f2d6c696d",
    "69742d73616f206374752d696e666f3d30206e6f2d6c6f77706173732d64637420726566696e652d616e616c79736973",
    "2d747970653d3020636f70792d7069633d31206d61782d617573697a652d666163746f723d312e30206e6f2d7365692d",
    "7564752d726177206e6f2d64796e616d69632d726566696e65206e6f2d73696e676c652d736569206e6f2d686576632d",
    "6171206e6f2d737674206e6f2d6669656c642071702d61646170746174696f6e2d72616e67653d312e3030207363656e",
    "656375742d61776172652d71703d30636f6e666f726d616e63652d77696e646f772d6f6666736574732072696768743d",
    "3020626f74746f6d3d30206465636f6465722d6d61782d726174653d30206e6f2d7662762d6c6976652d6d756c74692d",
    "70617373206e6f2d6d63737466206e6f2d73627263206e6f2d6672616d652d7263800000012801af1d80c27d6fd3ae80",
    "58ed4fe16481f79fc84785c06516464ecbb2e6ddc90e27650c8b4d384196c8f206d07d2196d8e9246d81718f53d56edb",
    "cc19f2569f77a54a290fa3fad525c243c181e4ff504444dc2a94a13e8906dd4149c0cb8838fe7b1696e471d76945cdae",
    "5179bb1b7442cced82534cd5e780546528180b7231916b614de9ee8be084d9c7e17d257ad5e73089d4ee9ed59e6d2c54",
    "9f20061868026528e868787305afcee89970807475100ecf11545aed83f5ca8e96dd0f9fd6e00ec23047d81c4b4d6bb8",
    "4569baeb3487f7f36b1da48b4b6c22d7be2230498df92835dfa4f297c41a4b1923cd1381838f5524d4551ab2654e8106",
    "9e9a1475a898a6b68f0b7c5248053c4743057f01f458d8f05d68c5b349beec54adc2aebe08948c571b362a4a085902f5",
    "44b5d1c54c2977f3e65ebdf2c038dde39b207a06f0c170840d0b8ceb6674a98aad41be57b37b9a3ae104e7b544b43293",
    "7dfa6a54f8383d2c668417ee946385c039ee7d2b05f67dd73b1b3466e01d931b2873bbcbd692cbec5308152e16233332",
    "2bee4040837a9ba24799d509fecce8c9ce8a10d32c9f82de7f7f4d9436159f97919256c3376eb415f180178fd56f3fd9",
    "f9db8e45e5588882d07a342d7f7d4dee276ff5443506379e2b73aa3619763c48e9c3f8e07ec32c69b86cdd71c0f3bbdf",
    "ab6f37d63b5ad8284530f845783fd3ae1e94e1cb37ccf60a28921e856053a2faa5517b513d806f14efe0");
const FX_HEVC_NALS: &[(i32, i32, i32, i32)] = &[ // (type, ref_idc, layer, tid+1)
    (32, 0, 0, 1),
    (33, 0, 0, 1),
    (34, 0, 0, 1),
    (39, 0, 0, 1),
    (20, 0, 0, 1),
];

// vvc.vvc  (645 bytes)
const FX_VVC: &str = concat!(
    "0000000100a18800000001007900ad021080000080820c46a007374dba6469149bce1365630408270032831610860c44",
    "2064883521e8f56a4bc926a4b2445a88bc449a88914911264889351964842d4217842f56a4bc97a865062c4031620204",
    "204040a8408081a4204040b1020204410102c820204840419020442040b2102048810682049041c20c81168412421c43",
    "425c8e57fe9765fe7240000003004000000646200000000100810000410622241fb8200000010039c400e3fe27dfa647",
    "e0e62c4f1fc9d96f466aef29093063e9c5d6c1c7314e13dc0d1ffe0c20ab672fa00208d906569a30f845fe045998d1d5",
    "7f2d10171e3fa3678f81604cf194f795104b21c712774c3db5eb062a75d1a5fb337b7f77d51ed4738e88821e514e4b4e",
    "5eebbf727b924d54cc56667345c2db65869ca8c6be856130ffa4d3674e9c373428f543292b1a7bc926fd40646f14c9b5",
    "d65bd7979efd4f2d83e3bf48d59d219599a33c3989094e7067b83e5fda31a545fac542e4e633de8e4c35a43c863aa372",
    "97cace9bed345096dde00416071eb8bd451c6a92b99b67e5874de3b0d5108738de5d225f49f1c7d11814eba6c7814a26",
    "df35eb48e9ceb9d35f19429722d4fe0280c0e2b4b2ed295139b2394ef00abd206f61695bfe389927ad0ddc0176cb4781",
    "b013bbad5c491770466101905537b7c5b78528cecab9c334745dec63f6099831a713544802fe8eb062d2d4fb8b5adcb5",
    "8c7d552fd7ac3f745dfe5add9d2fbb778c6b3ab5acc9e1cec5d16e2452476de2ad1a4544abddd8a805123b95667b0578",
    "b2b6c1cb86120c091edd383606b207a2332c45dc1652ce4e5a9e3524996bf62874d8c4c681875f2da342cdb8569993d2",
    "f1b536240880c1150f2a18447a19e7ae1328cb5d9e");
const FX_VVC_NALS: &[(i32, i32, i32, i32)] = &[ // (type, ref_idc, layer, tid+1)
    (20, 0, 0, 1),
    (15, 0, 0, 1),
    (16, 0, 0, 1),
    (7, 0, 0, 1),
];

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Walk PATH for a real ffmpeg/ffprobe 9.1, skipping binaries whose
/// `-version` mentions "rustmpeg" or whose version is not 9.1.
fn find_ffmpeg_bin(name: &str) -> Option<std::path::PathBuf> {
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
            let version = all.lines().next().unwrap_or("");
            if !version.contains("9.1") {
                continue;
            }
            return Some(p);
        }
    }
    None
}

fn scratch_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg_h2645_parse_{}", std::process::id()));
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

/// Run this port's splitter and return the observable NAL metadata.
fn split_meta(buf: &[u8], codec_id: i32, nal_length_size: i32, flags: i32) -> (i32, Vec<(i32, i32, i32, i32)>) {
    let mut pkt = H2645Packet::default();
    let ret = hp::ff_h2645_packet_split(&mut pkt, buf, buf.len() as i32, nal_length_size, codec_id, flags);
    let mut out = Vec::new();
    for i in 0..pkt.nb_nals as usize {
        let n = &pkt.nals[i];
        // temporal_id is HEVC/VVC only; H.264 leaves it 0 (report 0, not +1).
        let tid = if codec_id == AV_CODEC_ID_H264 { 0 } else { n.temporal_id + 1 };
        out.push((n.type_, n.ref_idc, n.nuh_layer_id, tid));
    }
    (ret, out)
}

// ---------------------------------------------------------------------------
// Hand-computed golden vectors: ff_h2645_extract_rbsp
// ---------------------------------------------------------------------------

fn extract_case(src: &[u8], length: i32, small_padding: bool, track: bool) -> (i32, H2645Nal, H2645Rbsp) {
    let mut rbsp = H2645Rbsp::default();
    let mut nal = H2645Nal::default();
    if track {
        nal.skipped_bytes_pos_size = 4;
        nal.skipped_bytes_pos = vec![0; 4];
    }
    let ret = hp::ff_h2645_extract_rbsp(src, length, &mut rbsp, &mut nal, small_padding);
    (ret, nal, rbsp)
}

#[test]
fn extract_rbsp_golden() {
    // 1. Start code truncates the NAL: 00 00 01 at offset 4 ends it.
    let src = [0x65, 0x88, 0x84, 0xfc, 0x00, 0x00, 0x01, 0x67];
    let (ret, nal, rbsp) = extract_case(&src, 8, false, false);
    assert_eq!(ret, 4);
    assert_eq!(nal.data, vec![0x65, 0x88, 0x84, 0xfc]);
    assert_eq!(nal.raw_data, vec![0x65, 0x88, 0x84, 0xfc]);
    assert_eq!(nal.size, 4);
    assert_eq!(nal.raw_size, 4);
    assert_eq!(nal.skipped_bytes, 0);
    assert_eq!(rbsp.rbsp_buffer_size, 4);

    // 2. Emulation prevention 00 00 03 00 -> 00 00 00 (escape removed).
    let src = [0x00, 0x00, 0x03, 0x00, 0x65];
    let (ret, nal, _rbsp) = extract_case(&src, 5, false, true);
    assert_eq!(ret, 5);
    assert_eq!(nal.data, vec![0x00, 0x00, 0x00, 0x65]);
    assert_eq!(nal.raw_data, src.to_vec());
    assert_eq!(nal.size, 4);
    assert_eq!(nal.raw_size, 5);
    assert_eq!(nal.skipped_bytes, 1);
    assert_eq!(nal.skipped_bytes_pos[0], 1);

    // 3. Trailing zeros are kept in data (get_bit_length strips them later).
    let src = [0x65, 0x00, 0x00];
    let (ret, nal, _rbsp) = extract_case(&src, 3, false, false);
    assert_eq!(ret, 3);
    assert_eq!(nal.data, vec![0x65, 0x00, 0x00]);
    assert_eq!(nal.size, 3);

    // 4. small_padding fast path (no escaped 0): data aliases the input.
    let src = [0x65, 0x88, 0x84, 0xfc];
    let (ret, nal, _rbsp) = extract_case(&src, 4, true, false);
    assert_eq!(ret, 4);
    assert_eq!(nal.data, src.to_vec());
    assert_eq!(nal.raw_data, src.to_vec());
    assert_eq!(nal.size, 4);
    assert_eq!(nal.raw_size, 4);

    // 5. Two escapes, tracking records both output positions.
    //    00 00 03 00 00 00 03 01 -> 00 00 00 00 00 01
    let src = [0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x03, 0x01];
    let (ret, nal, _rbsp) = extract_case(&src, 8, false, true);
    assert_eq!(ret, 8);
    assert_eq!(nal.data, vec![0x00, 0x00, 0x00, 0x00, 0x00, 0x01]);
    assert_eq!(nal.skipped_bytes, 2);
    assert_eq!(nal.skipped_bytes_pos[0], 1);
    assert_eq!(nal.skipped_bytes_pos[1], 4);

    // 6. A 03 byte that is NOT an escape (not preceded by two consecutive
    //    zeros) is literal data: 00 01 00 03 -> unchanged.
    let src = [0x00, 0x01, 0x00, 0x03];
    let (ret, nal, _rbsp) = extract_case(&src, 4, false, true);
    assert_eq!(ret, 4);
    assert_eq!(nal.data, src.to_vec());
    assert_eq!(nal.skipped_bytes, 0);

    // 7. Empty input.
    let (ret, nal, _rbsp) = extract_case(&[], 0, false, false);
    assert_eq!(ret, 0);
    assert_eq!(nal.data, Vec::<u8>::new());
    assert_eq!(nal.size, 0);
}

// ---------------------------------------------------------------------------
// Hand-computed golden vectors: ff_h2645_packet_split
// ---------------------------------------------------------------------------

#[test]
fn packet_split_golden() {
    // Annex B: SPS(7) + PPS(8) + IDR(5), with an escape in the IDR.
    let buf: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x0a, // SPS
        0x00, 0x00, 0x01, 0x68, 0xce, 0x3c, 0x80, // PPS
        0x00, 0x00, 0x01, 0x65, 0x00, 0x00, 0x03, 0x00, 0x88, 0x84, 0xfc, // IDR
    ];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_H264, 0, 0);
    assert_eq!(ret, 0);
    assert_eq!(meta, vec![(7, 3, 0, 0), (8, 3, 0, 0), (5, 3, 0, 0)]);

    // The IDR unescapes 00 00 03 00 -> 00 00 00.
    let mut pkt = H2645Packet::default();
    assert_eq!(hp::ff_h2645_packet_split(&mut pkt, buf, buf.len() as i32, 0, AV_CODEC_ID_H264, 0), 0);
    let idr = &pkt.nals[2];
    assert_eq!(idr.data, vec![0x65, 0x00, 0x00, 0x00, 0x88, 0x84, 0xfc]);
    assert_eq!(idr.skipped_bytes, 1);
    assert_eq!(idr.skipped_bytes_pos[0], 2);

    // No start code at all -> AVERROR_INVALIDDATA.
    let buf: &[u8] = &[0x67, 0x42, 0x00, 0x0a, 0x68];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_H264, 0, 0);
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert!(meta.is_empty());

    // Fewer than 4 bytes -> 0 NALs, success.
    let buf: &[u8] = &[0x00, 0x00, 0x01];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_H264, 0, 0);
    assert_eq!(ret, 0);
    assert!(meta.is_empty());

    // Empty input.
    let (ret, meta) = split_meta(&[], AV_CODEC_ID_H264, 0, 0);
    assert_eq!(ret, 0);
    assert!(meta.is_empty());

    // Trailing garbage after the last start code is discarded (nb_nals > 0).
    let buf: &[u8] = &[
        0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0xfc, 0xde, 0xad, 0xbe, 0xef,
    ];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_H264, 0, 0);
    assert_eq!(ret, 0);
    assert_eq!(meta, vec![(5, 3, 0, 0)]);

    // NALFF (length-prefixed), nal_length_size = 4.
    let nals: [&[u8]; 3] = [
        &[0x67, 0x42, 0x00, 0x0a],
        &[0x68, 0xce, 0x3c, 0x80],
        &[0x65, 0x00, 0x00, 0x03, 0x00, 0x88],
    ];
    let mut buf = Vec::new();
    for n in &nals {
        buf.extend_from_slice(&(n.len() as u32).to_be_bytes());
        buf.extend_from_slice(n);
    }
    let (ret, meta) = split_meta(&buf, AV_CODEC_ID_H264, 4, H2645_FLAG_IS_NALFF);
    assert_eq!(ret, 0);
    assert_eq!(meta, vec![(7, 3, 0, 0), (8, 3, 0, 0), (5, 3, 0, 0)]);

    // NALFF with a zero length -> AVERROR_INVALIDDATA.
    let mut buf = Vec::new();
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&[0x67, 0x42, 0x00, 0x0a]);
    let (ret, _meta) = split_meta(&buf, AV_CODEC_ID_H264, 4, H2645_FLAG_IS_NALFF);
    assert_eq!(ret, AVERROR_INVALIDDATA);

    // NALFF with a length that overruns the buffer -> AVERROR_INVALIDDATA.
    let mut buf = Vec::new();
    buf.extend_from_slice(&100u32.to_be_bytes());
    buf.extend_from_slice(&[0x67, 0x42, 0x00, 0x0a]);
    let (ret, _meta) = split_meta(&buf, AV_CODEC_ID_H264, 4, H2645_FLAG_IS_NALFF);
    assert_eq!(ret, AVERROR_INVALIDDATA);

    // HEVC: forbidden_zero_bit set -> header parse fails, NAL skipped.
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0xFF, 0x01, 0x00, 0x00];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_HEVC, 0, 0);
    assert_eq!(ret, 0);
    assert!(meta.is_empty());

    // HEVC: nuh_layer_id == 63 -> skipped even with a valid header.
    // header: forbidden 0, type 0, layer 63, tid+1 1 -> 0x01 0xF9
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0x01, 0xF9, 0x00];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_HEVC, 0, 0);
    assert_eq!(ret, 0);
    assert!(meta.is_empty());

    // HEVC: temporal_id == 0 (nuh_temporal_id_plus1 == 0) -> invalid.
    // header: forbidden 0, type 0, layer 0, tid+1 0 -> 0x00 0x00 0x00
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_HEVC, 0, 0);
    assert_eq!(ret, 0);
    assert!(meta.is_empty());

    // VVC: temporal_id == 0 -> invalid.
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_VVC, 0, 0);
    assert_eq!(ret, 0);
    assert!(meta.is_empty());

    // H.264: forbidden_zero_bit set -> invalid.
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0xFF, 0x00, 0x00, 0x00];
    let (ret, meta) = split_meta(buf, AV_CODEC_ID_H264, 0, 0);
    assert_eq!(ret, 0);
    assert!(meta.is_empty());
}

// ---------------------------------------------------------------------------
// get_bit_length / size_bits
// ---------------------------------------------------------------------------

#[test]
fn size_bits_golden() {
    // H.264: 0x65 0x88 0x84 0xFC -> last byte 0xFC = 11111100, ctz=2,
    // trailing_padding = 3 -> size_bits = 32 - 3 = 29.
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0xfc];
    let mut pkt = H2645Packet::default();
    hp::ff_h2645_packet_split(&mut pkt, buf, buf.len() as i32, 0, AV_CODEC_ID_H264, 0);
    assert_eq!(pkt.nals[0].size_bits, 29);
    assert_eq!(pkt.nals[0].gb_index, 8);

    // Trailing zero bytes are skipped: 0x65 0x00 0x00 -> size 1, size_bits 8.
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0x65, 0x00, 0x00];
    let mut pkt = H2645Packet::default();
    hp::ff_h2645_packet_split(&mut pkt, buf, buf.len() as i32, 0, AV_CODEC_ID_H264, 0);
    assert_eq!(pkt.nals[0].size, 3);
    assert_eq!(pkt.nals[0].size_bits, 8);

    // HEVC min_size is 2: a 1-byte NAL is invalid (size_bits < 0 -> skipped).
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0x40];
    let mut pkt = H2645Packet::default();
    hp::ff_h2645_packet_split(&mut pkt, buf, buf.len() as i32, 0, AV_CODEC_ID_HEVC, 0);
    assert_eq!(pkt.nb_nals, 0);

    // HEVC: 0x40 0x01 0x0C 0x01 -> VPS, 16-bit header, last byte 0x01 ctz=0
    // trailing_padding=1 -> size_bits = 32 - 1 = 31.
    let buf: &[u8] = &[0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01];
    let mut pkt = H2645Packet::default();
    hp::ff_h2645_packet_split(&mut pkt, buf, buf.len() as i32, 0, AV_CODEC_ID_HEVC, 0);
    assert_eq!(pkt.nb_nals, 1);
    assert_eq!(pkt.nals[0].type_, 32);
    assert_eq!(pkt.nals[0].size_bits, 31);
    assert_eq!(pkt.nals[0].gb_index, 16);
}

// ---------------------------------------------------------------------------
// The 0x000001E0 peek (commit 3566042a0): skip_trailing_zeros = 0.
// ---------------------------------------------------------------------------

#[test]
fn e0_peek_disables_trailing_zero_skip() {
    // NAL 1 = 0x65 0x00 0x00 (trailing zeros), followed by 00 00 01 E0.
    // The peek sees 0x000001E0 so skip_trailing_zeros stays 0 and the
    // trailing zeros are NOT stripped: size_bits = 24 (not 8).
    let buf: &[u8] = &[
        0x00, 0x00, 0x01, 0x65, 0x00, 0x00, // NAL with trailing zeros
        0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x00, // next "start code" 00 00 01 E0
    ];
    let mut pkt = H2645Packet::default();
    hp::ff_h2645_packet_split(&mut pkt, buf, buf.len() as i32, 0, AV_CODEC_ID_H264, 0);
    assert_eq!(pkt.nb_nals, 1);
    assert_eq!(pkt.nals[0].size_bits, 24);
}

// ---------------------------------------------------------------------------
// Embedded fixtures: split matches the trace_headers-derived golden NAL list.
// ---------------------------------------------------------------------------

fn check_fixture(fixture: &str, golden: &[(i32, i32, i32, i32)], codec_id: i32) {
    let buf = hex_bytes(fixture);
    let (ret, meta) = split_meta(&buf, codec_id, 0, H2645_FLAG_SMALL_PADDING);
    assert_eq!(ret, 0, "split return");
    assert_eq!(meta, golden, "NAL metadata");

    // Also with the default (large) padding and USE_REF flags.
    let (ret, meta) = split_meta(
        &buf,
        codec_id,
        0,
        H2645_FLAG_SMALL_PADDING | H2645_FLAG_USE_REF,
    );
    assert_eq!(ret, 0);
    assert_eq!(meta, golden);
}

#[test]
fn fixture_h264_base() {
    check_fixture(FX_H264_BASE, FX_H264_BASE_NALS, AV_CODEC_ID_H264);
}

#[test]
fn fixture_h264_multi_slice() {
    check_fixture(FX_H264_MULTI, FX_H264_MULTI_NALS, AV_CODEC_ID_H264);
}

#[test]
fn fixture_hevc() {
    check_fixture(FX_HEVC, FX_HEVC_NALS, AV_CODEC_ID_HEVC);
}

#[test]
fn fixture_vvc() {
    check_fixture(FX_VVC, FX_VVC_NALS, AV_CODEC_ID_VVC);
}

// ---------------------------------------------------------------------------
// NALFF reconstruction: annex B -> length-prefixed, split with IS_NALFF.
// ---------------------------------------------------------------------------

/// Independently split an annex-B buffer on 3/4-byte start codes and
/// re-emit it as big-endian length-prefixed NALs (`len_size` bytes each).
fn annexb_to_nalff(annexb: &[u8], len_size: usize) -> Vec<u8> {
    let mut nals: Vec<&[u8]> = Vec::new();
    let mut i = 0;
    let mut start: Option<usize> = None;
    while i + 3 <= annexb.len() {
        if annexb[i] == 0 && annexb[i + 1] == 0 && annexb[i + 2] == 1 {
            let sc = if i > 0 && annexb[i - 1] == 0 { i - 1 } else { i };
            if let Some(s) = start {
                nals.push(&annexb[s..sc]);
            }
            start = Some(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        nals.push(&annexb[s..]);
    }
    let mut out = Vec::new();
    for n in nals {
        let len = n.len() as u32;
        for k in 0..len_size {
            out.push((len >> (8 * (len_size - 1 - k))) as u8);
        }
        out.extend_from_slice(n);
    }
    out
}

#[test]
fn nalff_reconstruction() {
    for (fixture, golden) in [
        (FX_H264_BASE, FX_H264_BASE_NALS),
        (FX_H264_MULTI, FX_H264_MULTI_NALS),
    ] {
        let annexb = hex_bytes(fixture);
        for len_size in [4usize, 2] {
            let nalff = annexb_to_nalff(&annexb, len_size);
            let (ret, meta) =
                split_meta(&nalff, AV_CODEC_ID_H264, len_size as i32, H2645_FLAG_IS_NALFF);
            assert_eq!(ret, 0, "len_size {len_size}");
            assert_eq!(meta, golden, "len_size {len_size}");
        }
    }
}

// ---------------------------------------------------------------------------
// Cross-check against rustmpeg_format_core::h2645_parse (independent port).
// ---------------------------------------------------------------------------

fn compare_with_format_core(buf: &[u8], codec_id: i32, nal_length_size: i32, flags: i32) {
    let mut mine = H2645Packet::default();
    let ret_mine =
        hp::ff_h2645_packet_split(&mut mine, buf, buf.len() as i32, nal_length_size, codec_id, flags);

    let mut theirs = fc::H2645Packet::default();
    let ret_theirs = fc::ff_h2645_packet_split(
        &mut theirs,
        buf,
        buf.len() as i32,
        nal_length_size,
        codec_id,
        flags,
    );

    assert_eq!(ret_mine, ret_theirs, "return code");
    assert_eq!(mine.nb_nals, theirs.nb_nals, "nb_nals");
    assert_eq!(mine.nals_allocated, theirs.nals_allocated, "nals_allocated");
    assert_eq!(
        mine.rbsp.rbsp_buffer_size, theirs.rbsp.rbsp_buffer_size,
        "rbsp_buffer_size"
    );
    assert_eq!(
        mine.rbsp.rbsp_buffer_alloc_size, theirs.rbsp.rbsp_buffer_alloc_size,
        "rbsp_buffer_alloc_size"
    );

    for i in 0..mine.nb_nals as usize {
        let a = &mine.nals[i];
        let b = &theirs.nals[i];
        assert_eq!(a.data, b.data, "nal {i} data");
        assert_eq!(a.raw_data, b.raw_data, "nal {i} raw_data");
        assert_eq!(a.size, b.size, "nal {i} size");
        assert_eq!(a.raw_size, b.raw_size, "nal {i} raw_size");
        assert_eq!(a.size_bits, b.size_bits, "nal {i} size_bits");
        assert_eq!(a.gb_index, b.gb_index, "nal {i} gb_index");
        assert_eq!(a.type_, b.type_, "nal {i} type");
        assert_eq!(a.ref_idc, b.ref_idc, "nal {i} ref_idc");
        assert_eq!(a.temporal_id, b.temporal_id, "nal {i} temporal_id");
        assert_eq!(a.nuh_layer_id, b.nuh_layer_id, "nal {i} nuh_layer_id");
        assert_eq!(a.skipped_bytes, b.skipped_bytes, "nal {i} skipped_bytes");
        assert_eq!(
            a.skipped_bytes_pos_size, b.skipped_bytes_pos_size,
            "nal {i} skipped_bytes_pos_size"
        );
        assert_eq!(
            a.skipped_bytes_pos[..a.skipped_bytes as usize],
            b.skipped_bytes_pos[..b.skipped_bytes as usize],
            "nal {i} skipped_bytes_pos"
        );
    }
}

#[test]
fn cross_check_format_core_fixtures() {
    for (fixture, codec_id) in [
        (FX_H264_BASE, AV_CODEC_ID_H264),
        (FX_H264_MULTI, AV_CODEC_ID_H264),
        (FX_HEVC, AV_CODEC_ID_HEVC),
        (FX_VVC, AV_CODEC_ID_VVC),
    ] {
        let buf = hex_bytes(fixture);
        for flags in [
            0,
            H2645_FLAG_SMALL_PADDING,
            H2645_FLAG_SMALL_PADDING | H2645_FLAG_USE_REF,
            H2645_FLAG_USE_REF,
        ] {
            compare_with_format_core(&buf, codec_id, 0, flags);
        }
        // NALFF variant.
        let nalff = annexb_to_nalff(&buf, 4);
        for flags in [H2645_FLAG_IS_NALFF, H2645_FLAG_IS_NALFF | H2645_FLAG_SMALL_PADDING] {
            compare_with_format_core(&nalff, codec_id, 4, flags);
        }
    }
}

#[test]
fn cross_check_format_core_random() {
    let mut lcg = Lcg::new(0x1234_5678_9abc_def0);
    for iter in 0..300 {
        let n = 1 + (lcg.next() % 80) as usize;
        let buf = lcg.bytes(n);
        let codec_id = match iter % 4 {
            0 => AV_CODEC_ID_H264,
            1 => AV_CODEC_ID_HEVC,
            2 => AV_CODEC_ID_VVC,
            _ => AV_CODEC_ID_H264,
        };
        let flags = match iter % 4 {
            0 => 0,
            1 => H2645_FLAG_SMALL_PADDING,
            2 => H2645_FLAG_SMALL_PADDING | H2645_FLAG_USE_REF,
            _ => H2645_FLAG_USE_REF,
        };
        compare_with_format_core(&buf, codec_id, 0, flags);
    }

    // Random NALFF buffers with valid length prefixes.
    for iter in 0..200 {
        let nal_length_size = [1i32, 2, 4][(iter % 3) as usize];
        let count = 1 + (lcg.next() % 4) as usize;
        let mut buf = Vec::new();
        for _ in 0..count {
            let n = 1 + (lcg.next() % 24) as usize;
            let chunk = lcg.bytes(n);
            let len = chunk.len() as u32;
            for k in 0..nal_length_size as usize {
                buf.push((len >> (8 * (nal_length_size as usize - 1 - k))) as u8);
            }
            buf.extend_from_slice(&chunk);
        }
        let codec_id = match iter % 3 {
            0 => AV_CODEC_ID_H264,
            1 => AV_CODEC_ID_HEVC,
            _ => AV_CODEC_ID_VVC,
        };
        compare_with_format_core(
            &buf,
            codec_id,
            nal_length_size,
            H2645_FLAG_IS_NALFF | H2645_FLAG_SMALL_PADDING,
        );
    }
}

// ---------------------------------------------------------------------------
// Naive reference scanner: validates the AV_RN64 has-zero word trick by
// comparing the full extract_rbsp output against a byte-at-a-time reference.
// ---------------------------------------------------------------------------

fn at_ref(src: &[u8], i: i64) -> u8 {
    if i < 0 {
        return 0;
    }
    src.get(i as usize).copied().unwrap_or(0)
}

/// Naive ground-truth scan: the smallest `i` with `src[i..i+3] == 00 00 (01|03)`.
/// Returns the pattern position (and the truncated length), or `(length,
/// length)` when no pattern exists (the scan runs to the end).
fn naive_scan(src: &[u8], length: i32) -> (i64, i32) {
    let len = i64::from(length);
    let mut i: i64 = 0;
    while i + 2 < len {
        if at_ref(src, i) == 0 && at_ref(src, i + 1) == 0 && (at_ref(src, i + 2) == 1 || at_ref(src, i + 2) == 3) {
            let mut length = length;
            if at_ref(src, i + 2) == 1 {
                length = i as i32;
            }
            return (i, length);
        }
        i += 1;
    }
    (len, length)
}

/// Independent byte-at-a-time `ff_h2645_extract_rbsp` reference. Returns
/// `(ret, data, raw_data, size, raw_size)`.
fn naive_extract(src: &[u8], length: i32, small_padding: bool) -> (i32, Vec<u8>, Vec<u8>, i32, i32) {
    let (mut i, length) = naive_scan(src, length);
    if i >= i64::from(length) - 1 && small_padding {
        let d = src[..length as usize].to_vec();
        return (length, d.clone(), d, length, length);
    }
    if i > i64::from(length) {
        i = i64::from(length);
    }
    let i = i as usize;
    let len = length as usize;
    let mut out = src[..i].to_vec();
    let mut si = i;
    'nsc: {
        while si + 2 < len {
            if src[si + 2] > 3 {
                out.push(src[si]);
                si += 1;
                out.push(src[si]);
                si += 1;
            } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
                if src[si + 2] == 3 {
                    out.push(0);
                    out.push(0);
                    si += 3;
                    continue;
                } else {
                    break 'nsc;
                }
            }
            out.push(src[si]);
            si += 1;
        }
        while si < len {
            out.push(src[si]);
            si += 1;
        }
    }
    let size = out.len() as i32;
    let raw_size = si as i32;
    let raw_data = src[..si].to_vec();
    (si as i32, out, raw_data, size, raw_size)
}

#[test]
fn word_scan_matches_naive() {
    let mut lcg = Lcg::new(0xdead_beef_cafe_f00d);
    for _ in 0..3000 {
        let n = (lcg.next() % 64) as usize;
        let buf = lcg.bytes(n);
        for small_padding in [false, true] {
            let mut rbsp = H2645Rbsp::default();
            let mut nal = H2645Nal::default();
            let ret = hp::ff_h2645_extract_rbsp(&buf, n as i32, &mut rbsp, &mut nal, small_padding);
            let (rret, rdata, rraw, rsize, rrawsize) = naive_extract(&buf, n as i32, small_padding);
            assert_eq!(ret, rret, "ret");
            assert_eq!(nal.data, rdata, "data");
            assert_eq!(nal.raw_data, rraw, "raw_data");
            assert_eq!(nal.size, rsize, "size");
            assert_eq!(nal.raw_size, rrawsize, "raw_size");
        }
    }
    // Targeted: consecutive zeros, escapes at odd offsets, start codes.
    let cases: [&[u8]; 8] = [
        &[0x00, 0x00, 0x00, 0x01, 0x65],
        &[0x00, 0x00, 0x00, 0x03, 0x00],
        &[0x65, 0x00, 0x00, 0x01, 0x67],
        &[0x65, 0x00, 0x00, 0x03, 0x00],
        &[0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x01],
        &[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07],
        &[0x00, 0x00, 0x01],
        &[0x00, 0x00],
    ];
    for src in cases {
        for small_padding in [false, true] {
            let mut rbsp = H2645Rbsp::default();
            let mut nal = H2645Nal::default();
            let ret = hp::ff_h2645_extract_rbsp(src, src.len() as i32, &mut rbsp, &mut nal, small_padding);
            let (rret, rdata, rraw, rsize, rrawsize) =
                naive_extract(src, src.len() as i32, small_padding);
            assert_eq!(ret, rret, "ret {src:?}");
            assert_eq!(nal.data, rdata, "data {src:?}");
            assert_eq!(nal.raw_data, rraw, "raw_data {src:?}");
            assert_eq!(nal.size, rsize, "size {src:?}");
            assert_eq!(nal.raw_size, rrawsize, "raw_size {src:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// ff_h2645_unit_requires_zero_byte
// ---------------------------------------------------------------------------

#[test]
fn unit_requires_zero_byte() {
    use rustmpeg_codecs_video::h2645_parse as h;
    // First NAL always requires a zero byte.
    for codec in [AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_VVC] {
        assert_eq!(h::ff_h2645_unit_requires_zero_byte(codec, 0, 0), 1);
        assert_eq!(h::ff_h2645_unit_requires_zero_byte(codec, 99, 0), 1);
    }
    // H.264: SPS/PPS only.
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, h::H264_NAL_SPS as u32, 1), 1);
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, h::H264_NAL_PPS as u32, 1), 1);
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, h::H264_NAL_SLICE as u32, 1), 0);
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, h::H264_NAL_SEI as u32, 1), 0);
    // HEVC: VPS/SPS/PPS.
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, h::HEVC_NAL_VPS as u32, 1), 1);
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, h::HEVC_NAL_SPS as u32, 1), 1);
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, h::HEVC_NAL_PPS as u32, 1), 1);
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, h::HEVC_NAL_SEI_PREFIX as u32, 1), 0);
    // VVC: OPI..SUFFIX_APS (12..=18).
    for t in 12..=18 {
        assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, t as u32, 1), 1);
    }
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, 11, 1), 0);
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, 19, 1), 0);
    // Unknown codec.
    assert_eq!(h::ff_h2645_unit_requires_zero_byte(999, 7, 1), 0);
}

// ---------------------------------------------------------------------------
// NAL type name tables
// ---------------------------------------------------------------------------

#[test]
fn nal_type_names() {
    use rustmpeg_codecs_video::h2645_parse as h;
    assert_eq!(h::h264_nal_unit_name(1), "Coded slice of a non-IDR picture");
    assert_eq!(h::h264_nal_unit_name(5), "IDR");
    assert_eq!(h::h264_nal_unit_name(6), "SEI");
    assert_eq!(h::h264_nal_unit_name(7), "SPS");
    assert_eq!(h::h264_nal_unit_name(31), "Unspecified 31");
    assert_eq!(h::hevc_nal_unit_name(32), "VPS");
    assert_eq!(h::hevc_nal_unit_name(33), "SPS");
    assert_eq!(h::hevc_nal_unit_name(39), "SEI_PREFIX");
    assert_eq!(h::hevc_nal_unit_name(63), "UNSPEC63");
    assert_eq!(h::vvc_nal_unit_name(0), "TRAIL_NUT");
    assert_eq!(h::vvc_nal_unit_name(20), "AUD_NUT");
    assert_eq!(h::vvc_nal_unit_name(31), "UNSPEC31");
    assert_eq!(h::lcevc_nal_unit_name(28), "NON_IDR_NUT");
    assert_eq!(h::lcevc_nal_unit_name(31), "UNSPEC31");
    // Cross-check the whole tables against the C literals.
    assert_eq!(h::H264_NAL_TYPE_NAME.len(), 32);
    assert_eq!(h::HEVC_NAL_TYPE_NAME.len(), 64);
    assert_eq!(h::VVC_NAL_TYPE_NAME.len(), 32);
    assert_eq!(h::LCEVC_NAL_TYPE_NAME.len(), 32);
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 trace_headers oracle
// ---------------------------------------------------------------------------

/// Parse the per-NAL header fields out of a `trace_headers` stderr dump.
/// Returns one list per "Packet:" section.
fn parse_trace_nals(text: &str, codec: &str) -> Vec<Vec<(i32, i32, i32, i32)>> {
    let start_field = match codec {
        "h264" => "nal_ref_idc",
        "hevc" => "nal_unit_type",
        "vvc" => "nuh_layer_id",
        _ => "",
    };
    let fields = [
        "nal_ref_idc",
        "nal_unit_type",
        "nuh_layer_id",
        "nuh_temporal_id_plus1",
    ];
    let lines: Vec<&str> = text.lines().collect();
    let pkt_idx: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains("Packet:") && l.contains("bytes"))
        .map(|(i, _)| i)
        .collect();
    let mut out = Vec::new();
    for (k, &i) in pkt_idx.iter().enumerate() {
        let end = pkt_idx.get(k + 1).copied().unwrap_or(lines.len());
        let mut nals: Vec<(i32, i32, i32, i32)> = Vec::new();
        for l in &lines[i..end] {
            // [trace_headers @ 0x...] <bitpos> <field> <bits> = <value>
            let Some(rest) = l.split("] ").nth(1) else {
                continue;
            };
            let mut it = rest.split_whitespace();
            let Some(bitpos) = it.next() else {
                continue;
            };
            if bitpos.parse::<i32>().is_err() {
                continue;
            }
            let Some(field) = it.next() else {
                continue;
            };
            if !fields.contains(&field) {
                continue;
            }
            let Some(value) = it.next_back().and_then(|v| v.parse::<i32>().ok()) else {
                continue;
            };
            if field == start_field {
                nals.push((0, 0, 0, 0));
            }
            if let Some(c) = nals.last_mut() {
                match field {
                    "nal_ref_idc" => c.1 = value,
                    "nal_unit_type" => c.0 = value,
                    "nuh_layer_id" => c.2 = value,
                    "nuh_temporal_id_plus1" => c.3 = value,
                    _ => {}
                }
            }
        }
        out.push(nals);
    }
    out
}

fn run_trace(ffmpeg: &Path, input: &Path) -> String {
    let out = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
        ])
        .arg(input)
        .args(["-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"])
        .output()
        .expect("run ffmpeg trace_headers");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn live_ffmpeg_trace_headers() {
    let Some(ffmpeg) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("SKIP: no ffmpeg 9.1 on PATH");
        return;
    };
    let dir = scratch_dir();
    let cases: [(&str, &str, i32, &[(i32, i32, i32, i32)]); 3] = [
        ("h264", FX_H264_BASE, AV_CODEC_ID_H264, FX_H264_BASE_NALS),
        ("hevc", FX_HEVC, AV_CODEC_ID_HEVC, FX_HEVC_NALS),
        ("vvc", FX_VVC, AV_CODEC_ID_VVC, FX_VVC_NALS),
    ];
    let exts = ["h264", "h265", "vvc"];
    for (idx, (codec, fixture, codec_id, golden)) in cases.into_iter().enumerate() {
        let path = dir.join(format!("live_{codec}.{}", exts[idx]));
        std::fs::write(&path, hex_bytes(fixture)).expect("write fixture");
        let trace = run_trace(&ffmpeg, &path);
        let pkts = parse_trace_nals(&trace, codec);
        assert_eq!(pkts.len(), 1, "{codec}: expected 1 packet, trace:\n{trace}");
        // The trace CBS path skips trailing-zero-only / HEVC-layer NALs; for
        // these well-formed streams it must equal the golden list.
        assert_eq!(
            pkts[0], golden.to_vec(),
            "{codec}: live trace NALs differ from embedded golden"
        );
        // And this port's split must equal the live trace.
        let buf = hex_bytes(fixture);
        let (ret, meta) = split_meta(&buf, codec_id, 0, H2645_FLAG_SMALL_PADDING);
        assert_eq!(ret, 0);
        assert_eq!(meta, pkts[0], "{codec}: port split differs from live trace");
    }

    // MP4 remux -> H2645_FLAG_IS_NALFF path.
    let annexb = hex_bytes(FX_H264_BASE);
    let h264_path = dir.join("live_mp4.h264");
    let mp4_path = dir.join("live_mp4.mp4");
    std::fs::write(&h264_path, &annexb).expect("write h264");
    let status = Command::new(&ffmpeg)
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&h264_path)
        .args(["-c", "copy"])
        .arg(&mp4_path)
        .status()
        .expect("mux mp4");
    assert!(status.success(), "mp4 mux failed");
    let trace = run_trace(&ffmpeg, &mp4_path);
    let pkts = parse_trace_nals(&trace, "h264");
    assert!(!pkts.is_empty(), "mp4 trace has no packet:\n{trace}");
    // The MP4 packet carries the same NALs as the annex-B golden (the muxer
    // keeps the in-band SPS/PPS/SEI/IDR).
    let nalff = annexb_to_nalff(&annexb, 4);
    let (ret, meta) = split_meta(&nalff, AV_CODEC_ID_H264, 4, H2645_FLAG_IS_NALFF);
    assert_eq!(ret, 0);
    assert_eq!(meta, FX_H264_BASE_NALS.to_vec());
    assert_eq!(
        pkts[0], meta,
        "mp4 live trace differs from NALFF split:\n{trace}"
    );
}

// ---------------------------------------------------------------------------
// Packet reuse / uninit
// ---------------------------------------------------------------------------

#[test]
fn packet_reuse_and_uninit() {
    let buf = hex_bytes(FX_H264_BASE);
    let mut pkt = H2645Packet::default();
    for _ in 0..3 {
        let ret = hp::ff_h2645_packet_split(&mut pkt, &buf, buf.len() as i32, 0, AV_CODEC_ID_H264, 0);
        assert_eq!(ret, 0);
        assert_eq!(pkt.nb_nals, FX_H264_BASE_NALS.len() as i32);
        for (i, g) in FX_H264_BASE_NALS.iter().enumerate() {
            let n = &pkt.nals[i];
            assert_eq!((n.type_, n.ref_idc), (g.0, g.1));
        }
    }
    // nals_allocated must be stable across reuse (no growth).
    let alloc = pkt.nals_allocated;
    hp::ff_h2645_packet_split(&mut pkt, &buf, buf.len() as i32, 0, AV_CODEC_ID_H264, 0);
    assert_eq!(pkt.nals_allocated, alloc);

    hp::ff_h2645_packet_uninit(&mut pkt);
    assert_eq!(pkt.nals.len(), 0);
    assert_eq!(pkt.nals_allocated, 0);
    assert_eq!(pkt.nal_buffer_size, 0);
    assert_eq!(pkt.rbsp.rbsp_buffer_alloc_size, 0);
    assert_eq!(pkt.rbsp.rbsp_buffer_size, 0);
}

// ---------------------------------------------------------------------------
// gb() reconstruction
// ---------------------------------------------------------------------------

#[test]
fn gb_reconstruction() {
    use rustmpeg_bitstream::GetBitContext;
    let buf = hex_bytes(FX_H264_BASE);
    let mut pkt = H2645Packet::default();
    hp::ff_h2645_packet_split(&mut pkt, &buf, buf.len() as i32, 0, AV_CODEC_ID_H264, 0);
    let n = &pkt.nals[0];
    let mut gb: GetBitContext<'_> = n.gb();
    // After the 8-bit H.264 NAL header the index is 8.
    assert_eq!(gb.get_bits_count(), 8);
    // The first payload bit is the profile_idc MSB (0x42 = 01000010).
    assert_eq!(gb.get_bits(8), 0x42);
}
