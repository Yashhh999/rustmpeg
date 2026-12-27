//! Differential oracle test for the AV1 Coded Bitstream **read** side
//! (`libavformat/cbs_av1.c` + `libavcodec/cbs_av1.c` /
//! `cbs_av1_syntax_template.c`, FFmpeg release/9.1).
//!
//! The libavformat build is read-only (`CBS_WRITE 0`), untraced
//! (`CBS_TRACE 0`) and compiles out the metadata / padding / tile-list OBU
//! types (`CBS_AV1_OBU_* 0`); this test exercises exactly that
//! configuration.
//!
//! Fixtures are real AV1 streams produced with the system ffmpeg 9.1
//! (Gyan full build, libaom-av1):
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=WxH:rate=25 -frames:v N \
//!        -c:v libaom-av1 -cpu-used 8 -crf 30 -pix_fmt <fmt> -g <g> \
//!        [-tile-columns 1 -tile-rows 1] -f obu out.obu
//! ```
//!
//! * `key_64x48`     - 3 key frames, 64x64 yuv420p, 1 tile.
//! * `inter_64x48`   - 1 key + 4 inter frames, incl. a standalone
//!                     FRAME_HEADER (show_existing_frame) OBU.
//! * `tenbit_64x48`  - 3 key frames, yuv420p10le.
//! * `c444_66x50`    - 3 key frames, yuv444p, odd dimensions.
//! * `mono_64x48`    - 3 key frames, gray (mono_chrome).
//! * `tiles_128x96`  - 3 key frames, 2x2 tiles.
//!
//! Covered:
//! * Sequence-header decomposition (profile, dimensions, bit depth,
//!   chroma, order hints, CDEF/restoration flags) with known-answer
//!   checks.
//! * Frame-header decomposition (frame type, show_frame, order hints,
//!   refresh flags, tile geometry) and tile-group data sizing.
//! * The AV1CodecConfigurationRecord v1 extradata path (the actual
//!   libavformat use case: MOV/MP4 muxer extradata).
//! * The redundant-frame-header comparison path (the standalone
//!   FRAME_HEADER OBU followed by a TD + FRAME).
//! * Error paths: truncation, bad leb128, bad config record, unknown OBU
//!   type (ENOSYS skip), metadata OBU (ENOSYS skip).
//! * External oracle: the system ffprobe 9.1 (`-f obu -show_streams`)
//!   width/height/pix_fmt/profile compared against the CBS-derived values.
//!   Candidates whose `-version` mentions "rustmpeg" are skipped;
//!   `ORACLE_FFPROBE` overrides.  When no ffprobe is available the
//!   known-answer checks still run.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_formats_raw::cbs_av1::{
    av_clip_uintp2, av_log2, cbs_av1_get_relative_dist, cbs_av1_read_increment,
    cbs_av1_read_leb128, cbs_av1_read_ns, cbs_av1_read_subexp, cbs_av1_read_uvlc,
    cbs_av1_tile_log2, lavf_cbs_close, lavf_cbs_fragment_free, lavf_cbs_init, lavf_cbs_read,
    lavf_cbs_read_extradata, AV1RawFrameHeader, AV1RawOBU, AV1RawOBUContent, AV1RawSequenceHeader,
    AV1_OBU_FRAME, AV1_OBU_FRAME_HEADER, AV1_OBU_SEQUENCE_HEADER, AV1_OBU_TEMPORAL_DELIMITER,
    CodedBitstreamAV1Context, CodedBitstreamContext, CodedBitstreamFragment,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

// ---------------------------------------------------------------------------
// fixtures (hex, injected by gen script)
// ---------------------------------------------------------------------------

const KEY_64X48: &str = "12000a0a00000002aff79b5f200832d20214002f000000900ba0db71a42cce4df3782f0bb539af84e76fb4807c6637a4f2c64059981ccb99bea5aa5e304d8e489a408c2d7ae09abdaa62da2fd78949c54083d69b3923a9c6cc60da82b9f61406e11bf4ab2774d39fa2fd992fe91c46bd6a4e452ceb6cd9fff5b06dfeccdd022b9ab3164b75f8b9f2f3b32de4d38f663ef4a3092c9fa78dc1796bd874f43552d8a2c4247a7cb97ffdba8893e49bfd6a5f405688947fcc3722b35a135c171b7341e3fade4bc379bae2f799379619c5c20b2d9e8e17ed27dd1819e010fe1f19451e56a0dee24db9d664874f22ded229f4cb0d482696d69f7f6f386460d3f20f5c7d8512921eb12b9f16a8a97e4ed71676e6d428341b27bb1e7dd23e2f894b9d76e8a328f747cb4935cbfb66bbe6c4827ade4271fe6c48544c0389c38be7f4335d016590233574eddc303abac16ff2c77a1d32bc58767fba3ee6b62724f40e291b5a1c50b012000a0a00000002aff79b5f200832d20214002f000000900ba0db71a42cce4df3782f0bb539af84e76fb4807c6637a4f2c64059981ccb99bea5aa5e304d8e489a408c2d7ae09abdaa62da2fd78949c54083d69b3923a9c6cc60da82b9f61406e11bf4ab2774d39fa2fd992fe91c46bd6a4e452ceb6cd9fff5b06dfeccdd022b9ab3164b75f8b9f2f3b32de4d38f663ef4a3092c9fa78dc1796bd874f43552d8a2c4247a7cb97ffdba8893e49bfd6a5f405688947fcc3722b35a135c171b7341e3fade4bc379bae2f799379619c5c20b2d9e8e17ed27dd1819e010fe1f19451e56a0dee24db9d664874f22ded229f4cb0d482696d69f7f6f386460d3f20f5c7d8512921eb12b9f16a8a97e4ed71676e6d428341b27bb1e7dd23e2f894b9d76e8a328f747cb4935cbfb66bbe6c4827ade4271fe6c48544c0389c38be7f4335d016590233574eddc303abac16ff2c77a1d32bc58767fba3ee6b62724f40e291b5a1c50b012000a0a00000002aff79b5f200832d20214002f000000900ba0db71a42cce4df3782f0bb539af84e76fb4807c6637a4f2c64059981ccb99bea5aa5e304d8e489a408c2d7ae09abdaa62da2fd78949c54083d69b3923a9c6cc60da82b9f61406e11bf4ab2774d39fa2fd992fe91c46bd6a4e452ceb6cd9fff5b06dfeccdd022b9ab3164b75f8b9f2f3b32de4d38f663ef4a3092c9fa78dc1796bd874f43552d8a2c4247a7cb97ffdba8893e49bfd6a5f405688947fcc3722b35a135c171b7341e3fade4bc379bae2f799379619c5c20b2d9e8e17ed27dd1819e010fe1f19451e56a0dee24db9d664874f22ded229f4cb0d482696d69f7f6f386460d3f20f5c7d8512921eb12b9f16a8a97e4ed71676e6d428341b27bb1e7dd23e2f894b9d76e8a328f747cb4935cbfb66bbe6c4827ade4271fe6c48544c0389c38be7f4335d016590233574eddc303abac16ff2c77a1d32bc58767fba3ee6b62724f40e291b5a1c50b0";
const INTER_64X48: &str = "12000a0a00000002aff79b5f2008329303140026e00000802ba0db71c0fe904d5ee640e4ebb8fc7aadccec53c84a515a10abd1359c3365f3ae0a1958ee3204324a36525cf76a27a942ef9b126f7b15c245cea54cdc39d80f155b7e8eb42f69e465ef350a058ecb04b2182bf9dc8afa3c8c0863151b92f7fe34321fb4665d18f4f6524b8145c31d57140cb953470fd60e7533ba50172fa0fa59cf65d34aaf7bc64d8b8361b5839c74aa49d68bcc5f6a95b01d5ac14c6100706c11ab934b71705cd2475d9f48676a097e495821d819b6373339e0593d5ca8ff843881bf6176ba1742be3e7c5d9492b628b3254a6d07fa861fce24bcc31f28e58bac2bef383d26d0992fdf68ea6f76c93d0851cdcc56233e10913395aa9977a486ed39c216a209b2ee2c06592bcef40c9ed254911bb619d5eda36a1c59da2d7e9d02174d1f9f5f18b02b16befc2c81025c988decaf9693eea936529e2b1b1d347f8e8f9322ed9deb52d941ba01b3e8b23c076ca81d381fdf54be1c9ddb2297b8bec9e6e5672ae1835b49a93d2317b23bec1e2a234bfb5d324b2ab7d40fdfddf1fb7c64cd2809fea3bde4361d1200323e21027020000011ac00082140092eb88000dd3980a765ec532800853c705b77b72121b940a24fb38f3c295aeab77cbd86b0a3cb85cdcf2aa9087919639e23321329017040001011aba00821400900008000991032123301e100004086bc00208500240007009cc012001a01a81200321232032204c000a35e00104280120001009ff01200321233040008980086bc0020850024000200a240";
const TENBIT_64X48: &str = "12000a0a00000002aff79b5f280832f50214002f000410c28902badd350063ffc458623046b8d2e29914cb20f15adace446fbf8828c73f74ede65db0378e44bfe86f2038206c2b1e4835f05db44768f2d0d85a257f07e962ecd01e60a48e557021b1872b92d5c1d8f5445317ac2af72c934fd039de8f8aa1f4c2f0a0da371249b053d17e26d2177c8ce336f24431e9860d864517852627d29a208e8814c7309517a05753240bb4be55a9cc26ab3883a631e9855dfadf3a069f370b0d4f098305c5a4b2663592be41fac98fd6233e39dc2c23ae27b03458d3805914ac6452b4486f7186e796830a21dd58fe3da244a926fa4c1403ca1d808d08dc7a80371d3035ae917172a774f35927cad85b49ae0f382ff3b48e01fb2674fdddad18d7c1788622ad6657c1af35b3f6dc4e83dc4340eaa4defb731c3aa059886e359b79a6a507b9242afbdd4286d372d29e9365b7aafd2294b8bf851a7057e47bb68174328d7b622268172a9b9335ff73a16acc11bcd879677944bf20325056ab772446945cceec413a0b7fc012000a0a00000002aff79b5f280832f50214002f000410c28902badd350063ffc458623046b8d2e29914cb20f15adace446fbf8828c73f74ede65db0378e44bfe86f2038206c2b1e4835f05db44768f2d0d85a257f07e962ecd01e60a48e557021b1872b92d5c1d8f5445317ac2af72c934fd039de8f8aa1f4c2f0a0da371249b053d17e26d2177c8ce336f24431e9860d864517852627d29a208e8814c7309517a05753240bb4be55a9cc26ab3883a631e9855dfadf3a069f370b0d4f098305c5a4b2663592be41fac98fd6233e39dc2c23ae27b03458d3805914ac6452b4486f7186e796830a21dd58fe3da244a926fa4c1403ca1d808d08dc7a80371d3035ae917172a774f35927cad85b49ae0f382ff3b48e01fb2674fdddad18d7c1788622ad6657c1af35b3f6dc4e83dc4340eaa4defb731c3aa059886e359b79a6a507b9242afbdd4286d372d29e9365b7aafd2294b8bf851a7057e47bb68174328d7b622268172a9b9335ff73a16acc11bcd879677944bf20325056ab772446945cceec413a0b7fc012000a0a00000002aff79b5f280832f50214002f000410c28902badd350063ffc458623046b8d2e29914cb20f15adace446fbf8828c73f74ede65db0378e44bfe86f2038206c2b1e4835f05db44768f2d0d85a257f07e962ecd01e60a48e557021b1872b92d5c1d8f5445317ac2af72c934fd039de8f8aa1f4c2f0a0da371249b053d17e26d2177c8ce336f24431e9860d864517852627d29a208e8814c7309517a05753240bb4be55a9cc26ab3883a631e9855dfadf3a069f370b0d4f098305c5a4b2663592be41fac98fd6233e39dc2c23ae27b03458d3805914ac6452b4486f7186e796830a21dd58fe3da244a926fa4c1403ca1d808d08dc7a80371d3035ae917172a774f35927cad85b49ae0f382ff3b48e01fb2674fdddad18d7c1788622ad6657c1af35b3f6dc4e83dc4340eaa4defb731c3aa059886e359b79a6a507b9242afbdd4286d372d29e9365b7aafd2294b8bf851a7057e47bb68174328d7b622268172a9b9335ff73a16acc11bcd879677944bf20325056ab772446945cceec413a0b7fc0";
const C444_66X50: &str = "12000a0a200000032c1c4daf902032a0051400278006187384975900d8779cdf71aa35e4b562a8863e0c3142726327b2d07e634896fde9ba9168e3fbc971a4bd7198a3544db1fd9087a4c1e3650a01b24069282b9a6e0a7a24994501d209a8561c2c544afdec4655e9ee0b7f1a039f8aa8e9ac6d98ef94242900f054224100f649335c4679e5f5e8589aceeefabfecabf2b80058711e08b2023d32aa2f7245b641df3f2cd16f9d806f77c8fee1ffd960898bfdef8083aa588123e66c913df41f4b39ecba6955ef78c9b170c0f4f38a39ef624b75c4c33f11998f0992fc366115bf905a04ee3b2abee9cee176a7ee8f7338df3c0a8cce1d838803887d47c0eedd984486bae8efa0cff9f874270adc3f8a32039c7d0aeb129a1489626351ffcc64b06f733e35af369216cc905f88754ef20ce7f3ae5388bb23df9850cfb3daf72ae54c918a1ea632f90b58e742178f5ce4eca5a7d6f799db51b1d97accd8be2b06b1bdad57374afebb9b66873af42e3b4b75a6bb9974760e6158752f1adbe314dda404b3f309857e239454708964549f5e7253f74e67035385effb56cce18e8cfa6aeb31ae65bf97b80b8cba285ad7b74a92f3d7c3acc16ce2f7f7a188bb3aef65b8fce7c9404cc715e0f16bce317db33ff7653fc303c5bc951cd7eb1a0c56c72dc629386c96b5d1c469bbce46bb54c0eda1706daa42c56d03ca47e438b034e3870354e5c4821088a1889366eedb12ca4fa1f136cb4addab341f0d62877456490e1ef4b63287d3456cb15ac7217b98c85227b1f1ba20d0019d175f85eb7af2a1edd6aa0021a3e5339431eca26437825e941ec3bc5f18295f866e0567577a48a38baea6def2f4e1b1f5023e13b3bf1da5b89b5f7f442d0c680e0a0eef0e226ae0c3b9979c4857f8f6267ea34885212ec2c4703f4ff0dff21e7c7c156793e22df15d5bc77627df155801cd17b9e6adf96820b012000a0a200000032c1c4daf902032a0051400278006187384975900d8779cdf71aa35e4b562a8863e0c3142726327b2d07e634896fde9ba9168e3fbc971a4bd7198a3544db1fd9087a4c1e3650a01b24069282b9a6e0a7a24994501d209a8561c2c544afdec4655e9ee0b7f1a039f8aa8e9ac6d98ef94242900f054224100f649335c4679e5f5e8589aceeefabfecabf2b80058711e08b2023d32aa2f7245b641df3f2cd16f9d806f77c8fee1ffd960898bfdef8083aa588123e66c913df41f4b39ecba6955ef78c9b170c0f4f38a39ef624b75c4c33f11998f0992fc366115bf905a04ee3b2abee9cee176a7ee8f7338df3c0a8cce1d838803887d47c0eedd984486bae8efa0cff9f874270adc3f8a32039c7d0aeb129a1489626351ffcc64b06f733e35af369216cc905f88754ef20ce7f3ae5388bb23df9850cfb3daf72ae54c918a1ea632f90b58e742178f5ce4eca5a7d6f799db51b1d97accd8be2b06b1bdad57374afebb9b66873af42e3b4b75a6bb9974760e6158752f1adbe314dda404b3f309857e239454708964549f5e7253f74e67035385effb56cce18e8cfa6aeb31ae65bf97b80b8cba285ad7b74a92f3d7c3acc16ce2f7f7a188bb3aef65b8fce7c9404cc715e0f16bce317db33ff7653fc303c5bc951cd7eb1a0c56c72dc629386c96b5d1c469bbce46bb54c0eda1706daa42c56d03ca47e438b034e3870354e5c4821088a1889366eedb12ca4fa1f136cb4addab341f0d62877456490e1ef4b63287d3456cb15ac7217b98c85227b1f1ba20d0019d175f85eb7af2a1edd6aa0021a3e5339431eca26437825e941ec3bc5f18295f866e0567577a48a38baea6def2f4e1b1f5023e13b3bf1da5b89b5f7f442d0c680e0a0eef0e226ae0c3b9979c4857f8f6267ea34885212ec2c4703f4ff0dff21e7c7c156793e22df15d5bc77627df155801cd17b9e6adf96820b012000a0a200000032c1c4daf902032a0051400278006187384975900d8779cdf71aa35e4b562a8863e0c3142726327b2d07e634896fde9ba9168e3fbc971a4bd7198a3544db1fd9087a4c1e3650a01b24069282b9a6e0a7a24994501d209a8561c2c544afdec4655e9ee0b7f1a039f8aa8e9ac6d98ef94242900f054224100f649335c4679e5f5e8589aceeefabfecabf2b80058711e08b2023d32aa2f7245b641df3f2cd16f9d806f77c8fee1ffd960898bfdef8083aa588123e66c913df41f4b39ecba6955ef78c9b170c0f4f38a39ef624b75c4c33f11998f0992fc366115bf905a04ee3b2abee9cee176a7ee8f7338df3c0a8cce1d838803887d47c0eedd984486bae8efa0cff9f874270adc3f8a32039c7d0aeb129a1489626351ffcc64b06f733e35af369216cc905f88754ef20ce7f3ae5388bb23df9850cfb3daf72ae54c918a1ea632f90b58e742178f5ce4eca5a7d6f799db51b1d97accd8be2b06b1bdad57374afebb9b66873af42e3b4b75a6bb9974760e6158752f1adbe314dda404b3f309857e239454708964549f5e7253f74e67035385effb56cce18e8cfa6aeb31ae65bf97b80b8cba285ad7b74a92f3d7c3acc16ce2f7f7a188bb3aef65b8fce7c9404cc715e0f16bce317db33ff7653fc303c5bc951cd7eb1a0c56c72dc629386c96b5d1c469bbce46bb54c0eda1706daa42c56d03ca47e438b034e3870354e5c4821088a1889366eedb12ca4fa1f136cb4addab341f0d62877456490e1ef4b63287d3456cb15ac7217b98c85227b1f1ba20d0019d175f85eb7af2a1edd6aa0021a3e5339431eca26437825e941ec3bc5f18295f866e0567577a48a38baea6def2f4e1b1f5023e13b3bf1da5b89b5f7f442d0c680e0a0eef0e226ae0c3b9979c4857f8f6267ea34885212ec2c4703f4ff0dff21e7c7c156793e22df15d5bc77627df155801cd17b9e6adf96820b0";
const MONO_64X48: &str = "12000a0a00000002aff79b5f254032b10114002f0020824020dbcb58791e19bde3efddbef009092c44134a3974fcd9c97d1941c9c3310137bf05f56750427a63c11301b4fbf652ed0d730295de1466c80ea1f8a3ddcebfce7d0ebc408b094b939b6cbdb7c9ba19aa933c9c64a0b1cf77b47a779e5b7755e3049bd7d89c6923d3203453f7226c4ce715e18dca44a63ca342dac5ee2fdd0ffaed442b2dd643b749040509103aa921aa6c30537ef0f593b23b2d2e15be5f416c951d72ad71cfce94a31312000a0a00000002aff79b5f254032b10114002f0020824020dbcb58791e19bde3efddbef009092c44134a3974fcd9c97d1941c9c3310137bf05f56750427a63c11301b4fbf652ed0d730295de1466c80ea1f8a3ddcebfce7d0ebc408b094b939b6cbdb7c9ba19aa933c9c64a0b1cf77b47a779e5b7755e3049bd7d89c6923d3203453f7226c4ce715e18dca44a63ca342dac5ee2fdd0ffaed442b2dd643b749040509103aa921aa6c30537ef0f593b23b2d2e15be5f416c951d72ad71cfce94a31312000a0a00000002aff79b5f254032b10114002f0020824020dbcb58791e19bde3efddbef009092c44134a3974fcd9c97d1941c9c3310137bf05f56750427a63c11301b4fbf652ed0d730295de1466c80ea1f8a3ddcebfce7d0ebc408b094b939b6cbdb7c9ba19aa933c9c64a0b1cf77b47a779e5b7755e3049bd7d89c6923d3203453f7226c4ce715e18dca44a63ca342dac5ee2fdd0ffaed442b2dd643b749040509103aa921aa6c30537ef0f593b23b2d2e15be5f416c951d72ad71cfce94a313";
const TILES_128X96: &str = "12000a0a0000000337fbe6d7c80232c80714003abc0030c418240ae8005301dd350069cfe20b317d46272adc794e0f66dd7bcf2a08319fa7e61056d7b675a60dd8519c35f0abee253527f4e093def0cee055934dc387236c8f4d91225ac245732ab074c3322733f398856d206789f1e4d924fb26bd95be862e308c0d494cee2796f64b05e0223d288eb6d0b32f150f81a3c73dc46a2dc9311ac337a6f9d9d92ee8084ac74b7690a33f62c69d0bc4429cbabc1636d064826fbc7e3ebf5db744b5727e3cf8ddb0b6932c9a5faa18f8c0d34be0bd40e5fe0334e92ee87ad468e2e29b339363e0a08ee4de344b1ee7329188903b938b3b5a1f936ba1ef9f3656b429cea8eb1509ce4c4a83b53e2faba873cb8b8420b7c1c826c8954b7fad5fb91643998695d2fbf11ad818571bd86851ffd8ab97debd686263c920e97061a873dfe41585f08135515caaf8ff9bd5689d75657c1f0512a9bcff5b6b6e9d5aa9f50bb5a282cb42ffed84394ea9892e153abcb9adf3f0a901dbc6e3e4852f3db73f61b1694233eed12c141d08ad149611d64645453eba34d3e133da74798adc188bff7c1773cec3819e48985a655c1afd3341e358079c5f201476ecac0ea68a43427ced8844530dfd2233f96dbf6011c1fd2359640ff213a1315e525f295587ca8b97c1c6e1d0d56cb4ac8fa4c5f7023d665c6f3b8ea5f33e774b398c4ffbbbcc577443561e4e1d1a9cb1c4f2d65c9d3fc89a62ffc2f8d0cfe789f067c20ebf464213d81380926c87486eba5fd9a4d1d9285410d585cb7e1a1b172e2e48338cfc1bfd1d682672eba6ec97d92006292817e41c77d3991a1972f7c953d371ce6209347f0d3627c5e104837799add7c62cac775f854ef3109a568b5dd7bc75ffa9877cc6c3883d017d13dbd6031d3c31ad3cf98209395d4237df41cae5de643621e46ef4bd3cb19d0bcd3a259e751d62b49a21f22c5d16b7edc51159f64294b271363c8117b03bff83ccc865eebfe87efe380bba71663c01b17aab1b7d4899288f42a2cfcdbb434da8d380ded4d2c245a5c64afbc6c753cfdd828ec6503ceb30812e0bf0dc05166b564712dd842d0aad949ad58f355e396f4c4a29600f57bc82a5be9d602200b8dbd6f0497b17f8dfa28411862bb081e82241d634989a5941dede8f6757d9b94c623fe93f663645177544f66076fb0f44f70f930c92480c604f8e9fdaab2dc2c29d38bdc0573e27750c22bceb85ec17c8a071e60db2b59fab4b5fd5d80ac79c9bc0a3295c00d99b94b36e40393afa588acb3697b76b3d84e3faad627bd038a5e6f6ed570104c6aaa06be8e64e719d908175cbdc141427f8fe4ab2172f9cb164eaf48c1bc05ad96ddda69a937f4a46ba0b9fe0d23995ce5812000a0a0000000337fbe6d7c80232e70714003abc0028a992240ae8006601dd350069cfe20b317d46272adc794e0f66dd7bcf39fd0de50c20eaa567db3eb4a3bb2d18faf91759171c3508f432d0ccf3dd5dcfc3a7a6a90501987b4158b80917318b384ab1ebed9c32e3576af11d31bd7bc352b701d051f5d97e5576b7cec8bd8a9bb8b8acbce1b6f45662af7353261a0e7be9341bfd12b3d7e1dd567f1a1857c6fb994a397359a39d166adbe6122038a4d84ee8f3fa83f0a8a3bc28e68d63ccfd93165e72eb87af558c6d4bd315c07e16b87180c5590fdb4420f3f1ff97bad652edf30852621459ddf8c9b6af7f984976c18bfc37e928006d58efbc0bd0d0ab602f991fa6004f3b34c75e312edd7f15f038683cb9d29e3bd1bc5de06958e01c84f3a2e3a8230bee245b7e859819c1670e4be4230c2da2faa1b620d16fb0d07f6f7266c9606f08d11c43da58087ea47e98acc9b19afae2cb89c085a0d76406f74c5d4d8f5fb67fd493aee32c1d2b7eabdb779d731205559d703c6b11127d56d0d41e6c8eaf27af01dbc6e3e4852f3db73f61b1694233eed12c141d08ad149611d64645453eba34d3e133da74798adc26cf031693443a216e69b8eea93f993cdc259025dc833322ac1e1e127d078f8cd90dfe4e0f739526e35623a7b4bd2a3fd7890409e18ee349246b37b4bee5c2781236031dec2416d38ce18cdfc816ed0ab3bdbd7b3dec790f660efdd9dc07c9e944a08ad97734523c561bad6c069034f152fb1daf149d783e4695ac66ab8dc9fab3f49151151ba2ee6e5cdb08f756c4a690dcf067630bd0370f1402243f047c3c5339d8672b4935d64012a3c9bff165a17af6b2105027c899cee009745c259ff072a0ec95b672abe15240c504ba28393e6fe5ebd310f1fdb2f7ac296fcf3e63643d13bf7ed1efcb34efa141075918198f64836b8c4bc487c903d6049f4b4837d375a4ae097e7280fcb2265b2d6db6abd9110a71f31b475e18f11f8aa7ed6b800cc1ffcb967463bdade5e30dad643dbd479f6e9f0f62ade8d24621d2a77a7f38829932272a5dd172fdfc94f20fb79f6cc56667f35a0cb417c7d72b93d9aa6cc35d6e7990fbcf7bcfbc65351304d359f6c1674480a17a62b418b85279c461199d1b7654d888435f61ac502200b8dbd6f0497b17f8dfa2841187fb22a6e28ed30c41179dd818e0a45f3d5586a50f0b8be93f663645177544f6607f07802f0c0e08a4beeca6cbbffbb76dbba5799af0b6ac48ad003b22b32c9d89adb4dccbd5ffe681f45e12bc57f8b6cb3c636f025e79ddf44b1e5d32da69c2baffc81feef604ef2cada26052eaca60bf6de4de693e361bd15d94ce3024861e0e26bbf19d55000762d187e1e2382a824cea77046729b657095c5212dc410acf86d2f489ebc6886487cbcf96682ef340f44012000a0a0000000337fbe6d7c80232da0714003abc0020839c240ae8005e01db717d2b3519581e98c7ed0973740bb2dac4c114f1e814b29e5ac9929d611227b778123c4fd1003f129ef77a5f4e6725a3cce1e05a24ee5323cec484483872b55a3071b86128162598b40abb250b5d64e26796a301e9dc6ab68003b862499734623e19f8f6867bb48d25234964797ff4c8a5cbe3142e1b5d9b5a2065045156c941b79bff0d9d850bf50f6df800c56ae751c33992ac97822d574055ad3c048891f7993463e801e58dda5f10072bd8598e0d90e6a1febfd070d984afb1763afb31f30a78c60db005eceb717ea2a3b385b6f4b2b9d9cf3033d36a704fd3cd50f8a58c33e6a98d2bcb0fd8a621f86a13be04f267b20824adb8ed7913c8543c095dd3ee97951e58bdc4d124560eeaee2bc7b19be1fd08fa0c2ef5f3b9f156658da4f2e3553df33b5c6f924013a5f744c9e239d3d25a250f5229b75d19da7d7a58443228ca90ea17cfea7da973afe95bc970545b951923e5f9d7c4a2ef80650e7730a501dbc6e3e4852f3db73f61b1694233eed12c141d08ad149611d64645453eba34d3e133da74798adc18912f48833fdad323872ba400300e0c4fb9e1cc26d28fdde104428169c5d6b7e1f8e838512a0f3b1a366196deaf8beabcd3ddf5bce0c455d6a23c7133f28c5cb135df623e786eff3532a786f490665e6154ec3fdf1d53b4814b4009ffffd44d58d4be0c4ca7db72fae2f6529efa1ab647925d106d5971eff1b761d6a1969a35e79241e5e46c7d7adb9a18365581069f673309c52ea1d2979427bfa25cae3e123779ef0a3433480c02daa113b2369947727395059c3a4f7b66405fc890c651c33ff4e73566fb6f6b46b075d319474866f32e4d7e8fa82c568ccd40566bf290656a7e563cec0e7e6bc0006c879eb9dd209d000c0eff64b97d96906efc9b33257ab72a3c0bc48973cbd9fe6ed5f76b2bb6b2b0b2852131f5eada84501d443721fe63290b30439b10784e40bc2f8b61db1d172e26ab3c9bff390607d86751ada0a447489af959a7f70a90bc6d534190cfb4df2f6f2728e61256a236ac9196c9fa6de6e5191507d04626803de111327fcaa75d6067c3fabf681564655d4adb5a602400b8dbd6f0497b17f8dfa284118c1666784f1575feef8607390986d2696a526f56e0103353c0e93f663645177544f66080f5d49b11d736a06b09a5dacc87f60be884ad2a6116c239fcfdbe362dd7e3ec76e6edfa9e8108ec61f27b4f0e712a4fd3a5768274d4f1b305c9d89a2a0e2094ac4abf6834893568167a22203c0d5b6fda8c904d55f3e283b4054f3c4564b6edb7b23a351fce75cd0ca0cc7dde3094729d46fdb990dc960c76aca2d9fbeacb1c69282f03c8221bc765ee410cc4abddf46fbcf320";

/// AV1CodecConfigurationRecord v1 extradata extracted from the MP4
/// (`ffprobe -show_streams -show_data` on a `-c copy -f mp4` remux of
/// `key_64x48`): `81 00 0c 00` followed by the sequence-header OBU.
const AV1C_EXTRADATA: &str = "81000c000a0a00000002aff79b5f2008";

fn hex(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// CBS driver
// ---------------------------------------------------------------------------

fn parse(data: &[u8]) -> (Box<CodedBitstreamContext>, CodedBitstreamFragment) {
    let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).expect("lavf_cbs_init");
    let mut frag = CodedBitstreamFragment::default();
    let err = lavf_cbs_read(&mut ctx, &mut frag, None, data);
    assert_eq!(err, 0, "lavf_cbs_read failed: {err}");
    (ctx, frag)
}


/// `lavf_cbs_close` (the generic layer takes `&mut Option<Box<..>>`).
fn close_ctx(ctx: Box<CodedBitstreamContext>) {
    let mut opt = Some(ctx);
    lavf_cbs_close(&mut opt);
}

fn sequence_header(frag: &CodedBitstreamFragment) -> Option<AV1RawSequenceHeader> {
    frag.units.iter().find_map(|u| {
        // Only a real SEQUENCE HEADER unit carries a sequence header; the
        // other unit types' zeroed content also matches the enum's default
        // variant (as in C, where the union is zero-initialised).
        if u.type_ != AV1_OBU_SEQUENCE_HEADER as u32 {
            return None;
        }
        let obu = u.content_as::<AV1RawOBU>()?;
        match &obu.obu {
            AV1RawOBUContent::SequenceHeader(s) => Some(s.clone()),
            _ => None,
        }
    })
}

fn frame_headers(frag: &CodedBitstreamFragment) -> Vec<AV1RawFrameHeader> {
    frag.units
        .iter()
        .filter_map(|u| {
            if u.type_ != AV1_OBU_FRAME as u32 && u.type_ != AV1_OBU_FRAME_HEADER as u32 {
                return None;
            }
            let obu = u.content_as::<AV1RawOBU>()?;
            match &obu.obu {
                AV1RawOBUContent::Frame(f) => Some(f.header.clone()),
                AV1RawOBUContent::FrameHeader(h) => Some(h.clone()),
                _ => None,
            }
        })
        .collect()
}

fn unit_types(frag: &CodedBitstreamFragment) -> Vec<u32> {
    frag.units.iter().map(|u| u.type_).collect()
}

/// `pix_fmt` implied by the sequence header's colour config.
fn cbs_pix_fmt(seq: &AV1RawSequenceHeader) -> &'static str {
    let cc = &seq.color_config;
    if cc.mono_chrome != 0 {
        return if cc.high_bitdepth != 0 {
            "gray10le"
        } else {
            "gray"
        };
    }
    let bd = if cc.twelve_bit != 0 {
        12
    } else if cc.high_bitdepth != 0 {
        10
    } else {
        8
    };
    match (cc.subsampling_x, cc.subsampling_y, bd) {
        (1, 1, 8) => "yuv420p",
        (1, 1, 10) => "yuv420p10le",
        (1, 1, 12) => "yuv420p12le",
        (0, 0, 8) => "yuv444p",
        (0, 0, 10) => "yuv444p10le",
        (0, 0, 12) => "yuv444p12le",
        (1, 0, 8) => "yuv422p",
        (1, 0, 10) => "yuv422p10le",
        _ => "unknown",
    }
}

fn cbs_profile(seq: &AV1RawSequenceHeader) -> &'static str {
    match seq.seq_profile {
        0 => "Main",
        1 => "High",
        2 => "Professional",
        _ => "Unknown",
    }
}

// ---------------------------------------------------------------------------
// live ffprobe oracle
// ---------------------------------------------------------------------------

/// Locate the system ffprobe 9.1.  Cargo prepends the workspace
/// `target/debug` directory (which contains this project's own ffprobe
/// shim) to PATH, so candidates are probed and the first one whose
/// `-version` does not mention "rustmpeg" wins.  `ORACLE_FFPROBE`
/// overrides.
fn system_ffprobe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFPROBE") {
        return Some(p.into());
    }
    let exe = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains("ffprobe version") && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

/// `(width, height, pix_fmt, profile)` from `ffprobe -f obu -show_streams`.
fn ffprobe_stream(ffprobe: &Path, path: &Path) -> Option<(i32, i32, String, String)> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-f",
            "obu",
            "-show_streams",
            "-show_entries",
            "stream=width,height,pix_fmt,profile",
            "-of",
            "default=nw=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut width = None;
    let mut height = None;
    let mut pix_fmt = None;
    let mut profile = None;
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k {
                "width" => width = v.parse().ok(),
                "height" => height = v.parse().ok(),
                "pix_fmt" => pix_fmt = Some(v.to_string()),
                "profile" => profile = Some(v.to_string()),
                _ => {}
            }
        }
    }
    Some((
        width?,
        height?,
        pix_fmt?,
        profile.unwrap_or_else(|| "Unknown".to_string()),
    ))
}

/// Unique temp path for a fixture (tests run in parallel).
fn temp_fixture(tag: &str, data: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_cbs_av1_{}_{}",
        std::process::id(),
        tag
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{tag}.obu"));
    std::fs::write(&path, data).unwrap();
    path
}

// ---------------------------------------------------------------------------
// primitive known-answer tests
// ---------------------------------------------------------------------------

#[test]
fn primitives_known() {
    assert_eq!(av_log2(0), 0);
    assert_eq!(av_log2(1), 0);
    assert_eq!(av_log2(7), 2);
    assert_eq!(av_log2(8), 3);
    assert_eq!(av_log2(u32::MAX), 31);

    assert_eq!(cbs_av1_tile_log2(1, 1), 0);
    assert_eq!(cbs_av1_tile_log2(1, 2), 1);
    assert_eq!(cbs_av1_tile_log2(4, 9), 2);
    assert_eq!(cbs_av1_tile_log2(64, 64), 0);

    let mut seq = AV1RawSequenceHeader::default();
    assert_eq!(cbs_av1_get_relative_dist(&seq, 5, 3), 0);
    seq.enable_order_hint = 1;
    seq.order_hint_bits_minus_1 = 3;
    assert_eq!(cbs_av1_get_relative_dist(&seq, 5, 3), 2);
    assert_eq!(cbs_av1_get_relative_dist(&seq, 3, 5), -2);
    assert_eq!(cbs_av1_get_relative_dist(&seq, 10, 1), -7);
    assert_eq!(cbs_av1_get_relative_dist(&seq, 1, 10), 7);

    // uvlc: 0 -> "1", 1 -> "010", 3 -> "00100".
    let mut g = GetBitContext::init_get_bits(&[0x80u8]);
    let mut v = 0;
    assert_eq!(cbs_av1_read_uvlc(&mut g, "k", &mut v, 0, u32::MAX), 0);
    assert_eq!(v, 0);
    let mut g = GetBitContext::init_get_bits(&[0x40u8]);
    assert_eq!(cbs_av1_read_uvlc(&mut g, "k", &mut v, 0, u32::MAX), 0);
    assert_eq!(v, 1);
    let mut g = GetBitContext::init_get_bits(&[0x20u8]);
    assert_eq!(cbs_av1_read_uvlc(&mut g, "k", &mut v, 0, u32::MAX), 0);
    assert_eq!(v, 3);

    // ns(3): "0"->0, "10"->1, "11"->2.
    for (bits, want) in [(0x00u8, 0u32), (0x80, 1), (0xc0, 2)] {
        let arr = [bits];
        let mut g = GetBitContext::init_get_bits(&arr);
        assert_eq!(cbs_av1_read_ns(&mut g, 3, "k", &mut v), 0);
        assert_eq!(v, want);
    }

    // increment 0..3: "0"->0, "10"->1, "110"->2, "111"->3.
    for (bits, want) in [(0x00u8, 0u32), (0x80, 1), (0xc0, 2), (0xe0, 3)] {
        let arr = [bits];
        let mut g = GetBitContext::init_get_bits(&arr);
        assert_eq!(cbs_av1_read_increment(&mut g, 0, 3, "k", &mut v), 0);
        assert_eq!(v, want);
    }

    // subexp(range_max=1025): 5 -> "0101", 20 -> "11001000".
    let mut g = GetBitContext::init_get_bits(&[0x50u8]);
    assert_eq!(cbs_av1_read_subexp(&mut g, 1025, "k", &mut v), 0);
    assert_eq!(v, 5);
    let mut g = GetBitContext::init_get_bits(&[0xc8u8]);
    assert_eq!(cbs_av1_read_subexp(&mut g, 1025, "k", &mut v), 0);
    assert_eq!(v, 20);

    // leb128: 300 -> ac 02; u32::MAX -> ff ff ff ff 0f.
    let mut g = GetBitContext::init_get_bits(&[0xac, 0x02]);
    let mut w = 0u64;
    assert_eq!(cbs_av1_read_leb128(&mut g, "k", &mut w), 0);
    assert_eq!(w, 300);
    let mut g = GetBitContext::init_get_bits(&[0xff, 0xff, 0xff, 0xff, 0x0f]);
    assert_eq!(cbs_av1_read_leb128(&mut g, "k", &mut w), 0);
    assert_eq!(w, u64::from(u32::MAX));
}

// ---------------------------------------------------------------------------
// fixture known-answer tests
// ---------------------------------------------------------------------------

#[test]
fn key_64x48_known() {
    let data = hex(KEY_64X48);
    let (ctx, mut frag) = parse(&data);
    assert_eq!(
        unit_types(&frag),
        vec![
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_SEQUENCE_HEADER as u32,
            AV1_OBU_FRAME as u32,
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_SEQUENCE_HEADER as u32,
            AV1_OBU_FRAME as u32,
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_SEQUENCE_HEADER as u32,
            AV1_OBU_FRAME as u32,
        ]
    );

    let seq = sequence_header(&frag).expect("sequence header");
    assert_eq!(seq.seq_profile, 0);
    assert_eq!(seq.still_picture, 0);
    assert_eq!(seq.reduced_still_picture_header, 0);
    assert_eq!(seq.max_frame_width_minus_1, 63);
    assert_eq!(seq.max_frame_height_minus_1, 47);
    assert_eq!(seq.frame_width_bits_minus_1, 5);
    assert_eq!(seq.frame_height_bits_minus_1, 5);
    assert_eq!(seq.enable_order_hint, 1);
    assert_eq!(seq.order_hint_bits_minus_1, 6);
    assert_eq!(seq.use_128x128_superblock, 0);
    assert_eq!(seq.enable_superres, 0);
    assert_eq!(seq.enable_cdef, 1);
    assert_eq!(seq.enable_restoration, 0);
    assert_eq!(seq.film_grain_params_present, 0);
    assert_eq!(seq.color_config.high_bitdepth, 0);
    assert_eq!(seq.color_config.mono_chrome, 0);
    assert_eq!(seq.color_config.color_range, 0);
    assert_eq!(seq.color_config.subsampling_x, 1);
    assert_eq!(seq.color_config.subsampling_y, 1);
    assert_eq!(cbs_pix_fmt(&seq), "yuv420p");
    assert_eq!(cbs_profile(&seq), "Main");

    let frames = frame_headers(&frag);
    assert_eq!(frames.len(), 3);
    for fh in &frames {
        assert_eq!(fh.show_existing_frame, 0);
        assert_eq!(fh.frame_type, 0); // AV1_FRAME_KEY
        assert_eq!(fh.show_frame, 1);
        assert_eq!(fh.frame_width_minus_1, 63);
        assert_eq!(fh.frame_height_minus_1, 47);
        assert_eq!(fh.order_hint, 0);
        assert_eq!(fh.refresh_frame_flags, 0xff);
        assert_eq!(fh.tile_cols, 1);
        assert_eq!(fh.tile_rows, 1);
    }

    // Tile-group data: the FRAME OBU payload minus the frame header.
    let tg = frag.units[2].content_as::<AV1RawOBU>().unwrap();
    let AV1RawOBUContent::Frame(f) = &tg.obu else {
        panic!("unit 2 is not a frame");
    };
    assert_eq!(f.tile_group.tile_data.data_size, 329);
    assert_eq!(f.tile_group.tile_start_and_end_present_flag, 0);
    assert_eq!(f.tile_group.tg_start, 0);
    assert_eq!(f.tile_group.tg_end, 0);
    assert_eq!(f.tile_group.tile_data.data.len(), 329);
    // cbs_av1_ref_tile_data() is called twice at the same bit position for
    // a single-tile frame (the tile-group header is empty), so the whole
    // tile-group data view equals the tile data: FRAME OBU payload (338)
    // minus the 9-byte frame header.
    assert_eq!(f.tile_group.data_size, 329);

    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

#[test]
fn inter_64x48_known() {
    let data = hex(INTER_64X48);
    let (ctx, mut frag) = parse(&data);
    assert_eq!(
        unit_types(&frag),
        vec![
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_SEQUENCE_HEADER as u32,
            AV1_OBU_FRAME as u32,
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_FRAME as u32,
            AV1_OBU_FRAME as u32,
            AV1_OBU_FRAME as u32,
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_FRAME_HEADER as u32,
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_FRAME as u32,
            AV1_OBU_TEMPORAL_DELIMITER as u32,
            AV1_OBU_FRAME as u32,
        ]
    );

    let frames = frame_headers(&frag);
    assert_eq!(frames.len(), 7);
    // key frame
    assert_eq!(frames[0].frame_type, 0);
    assert_eq!(frames[0].show_frame, 1);
    assert_eq!(frames[0].order_hint, 0);
    assert_eq!(frames[0].refresh_frame_flags, 0xff);
    // inter frames
    assert_eq!(frames[1].frame_type, 1);
    assert_eq!(frames[1].show_frame, 0);
    assert_eq!(frames[1].order_hint, 4);
    assert_eq!(frames[2].order_hint, 2);
    assert_eq!(frames[3].show_frame, 1);
    assert_eq!(frames[3].order_hint, 1);
    // standalone FRAME_HEADER: show_existing_frame = 1
    assert_eq!(frames[4].show_existing_frame, 1);
    assert_eq!(frames[4].frame_to_show_map_idx, 2);
    // trailing inter frames
    assert_eq!(frames[5].frame_type, 1);
    assert_eq!(frames[5].show_frame, 1);
    assert_eq!(frames[5].order_hint, 3);
    assert_eq!(frames[6].frame_type, 1);
    assert_eq!(frames[6].show_frame, 1);
    assert_eq!(frames[6].order_hint, 4);

    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

#[test]
fn tenbit_64x48_known() {
    let data = hex(TENBIT_64X48);
    let (ctx, mut frag) = parse(&data);
    let seq = sequence_header(&frag).unwrap();
    assert_eq!(seq.color_config.high_bitdepth, 1);
    assert_eq!(seq.color_config.twelve_bit, 0);
    assert_eq!(cbs_pix_fmt(&seq), "yuv420p10le");
    let frames = frame_headers(&frag);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].frame_width_minus_1, 63);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

#[test]
fn c444_66x50_known() {
    let data = hex(C444_66X50);
    let (ctx, mut frag) = parse(&data);
    let seq = sequence_header(&frag).unwrap();
    assert_eq!(seq.seq_profile, 1); // AV_PROFILE_AV1_HIGH
    assert_eq!(seq.max_frame_width_minus_1, 65);
    assert_eq!(seq.max_frame_height_minus_1, 49);
    assert_eq!(seq.color_config.subsampling_x, 0);
    assert_eq!(seq.color_config.subsampling_y, 0);
    assert_eq!(cbs_pix_fmt(&seq), "yuv444p");
    assert_eq!(cbs_profile(&seq), "High");
    let frames = frame_headers(&frag);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].frame_width_minus_1, 65);
    assert_eq!(frames[0].frame_height_minus_1, 49);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

#[test]
fn mono_64x48_known() {
    let data = hex(MONO_64X48);
    let (ctx, mut frag) = parse(&data);
    let seq = sequence_header(&frag).unwrap();
    assert_eq!(seq.color_config.mono_chrome, 1);
    assert_eq!(seq.color_config.color_range, 1);
    assert_eq!(cbs_pix_fmt(&seq), "gray");
    let frames = frame_headers(&frag);
    assert_eq!(frames.len(), 3);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

#[test]
fn tiles_128x96_known() {
    let data = hex(TILES_128X96);
    let (ctx, mut frag) = parse(&data);
    let seq = sequence_header(&frag).unwrap();
    assert_eq!(seq.max_frame_width_minus_1, 127);
    assert_eq!(seq.max_frame_height_minus_1, 95);
    let frames = frame_headers(&frag);
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].tile_cols, 2);
    assert_eq!(frames[0].tile_rows, 2);
    let tg = frag.units[2].content_as::<AV1RawOBU>().unwrap();
    let AV1RawOBUContent::Frame(f) = &tg.obu else {
        panic!("unit 2 is not a frame");
    };
    // 4 tiles, single tile group covering all of them.
    assert_eq!(f.tile_group.tg_start, 0);
    assert_eq!(f.tile_group.tg_end, 3);
    assert_eq!(f.tile_group.tile_data.data_size, 956);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

// ---------------------------------------------------------------------------
// AV1CodecConfigurationRecord
// ---------------------------------------------------------------------------

#[test]
fn av1_codec_configuration_record() {
    let data = hex(AV1C_EXTRADATA);
    let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    // header = true: the high bit marks the AV1CodecConfigurationRecord.
    // The generic layer's header=true entry point is read_extradata.
    let mut par = AVCodecParameters::default();
    par.extradata = data.clone();
    let err = lavf_cbs_read_extradata(&mut ctx, &mut frag, &par);
    assert_eq!(err, 0);
    assert_eq!(frag.units.len(), 1);
    assert_eq!(frag.units[0].type_, AV1_OBU_SEQUENCE_HEADER as u32);
    assert_eq!(frag.units[0].data_size, 12);
    let seq = sequence_header(&frag).unwrap();
    assert_eq!(seq.max_frame_width_minus_1, 63);
    assert_eq!(seq.max_frame_height_minus_1, 47);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);

    // A 4-byte record with no OBUs is accepted.
    let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let mut par = AVCodecParameters::default();
    par.extradata = vec![0x81, 0x00, 0x0c, 0x00];
    let err = lavf_cbs_read_extradata(&mut ctx, &mut frag, &par);
    assert_eq!(err, 0);
    assert_eq!(frag.units.len(), 0);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);

    // Unknown version / undersized record are rejected.
    for bad in [
        vec![0x80u8, 0x00, 0x0c, 0x00],
        vec![0x81, 0x00, 0x00],
    ] {
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        let mut par = AVCodecParameters::default();
        par.extradata = bad;
        let err = lavf_cbs_read_extradata(&mut ctx, &mut frag, &par);
        assert_eq!(err, AVERROR_INVALIDDATA);
        lavf_cbs_fragment_free(&mut frag);
        close_ctx(ctx);
    }
}

// ---------------------------------------------------------------------------
// error paths
// ---------------------------------------------------------------------------

#[test]
fn truncation_errors() {
    let data = hex(KEY_64X48);
    // Cut in the middle of the first FRAME OBU payload.
    for cut in [15usize, 100, 354, 709] {
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        let err = lavf_cbs_read(&mut ctx, &mut frag, None, &data[..cut]);
        assert_eq!(err, AVERROR_INVALIDDATA, "cut at {cut}");
        lavf_cbs_fragment_free(&mut frag);
        close_ctx(ctx);
    }
    // Empty input is a valid empty fragment.
    let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(lavf_cbs_read(&mut ctx, &mut frag, None, &[]), 0);
    assert_eq!(frag.units.len(), 0);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

#[test]
fn metadata_and_unknown_obus_are_skipped() {
    // TD + METADATA (type 5) + TD.  The libavformat build compiles the
    // metadata OBU out: read_unit returns ENOSYS and the generic layer
    // leaves the unit in bitstream form.
    let data: &[u8] = &[
        0x12, 0x00, 0x2a, 0x02, 0xaa, 0xbb, 0x12, 0x00,
    ];
    let (ctx, mut frag) = parse(data);
    assert_eq!(frag.units.len(), 3);
    assert_eq!(frag.units[1].type_, 5);
    assert!(frag.units[1].content_as::<AV1RawOBU>().is_none());
    assert_eq!(frag.units[1].data(), &[0x2a, 0x02, 0xaa, 0xbb]);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);

    // Reserved OBU type 9: ENOSYS, skipped.
    let data: &[u8] = &[0x4a, 0x00];
    let (ctx, mut frag) = parse(data);
    assert_eq!(frag.units.len(), 1);
    assert!(frag.units[0].content_as::<AV1RawOBU>().is_none());
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

// ---------------------------------------------------------------------------
// live ffprobe oracle
// ---------------------------------------------------------------------------

#[test]
fn ffprobe_oracle() {
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("ffprobe_oracle: no system ffprobe 9.1 on PATH, skipping");
        return;
    };
    eprintln!("ffprobe_oracle: using {}", ffprobe.display());

    let fixtures: &[(&str, &str)] = &[
        ("key_64x48", KEY_64X48),
        ("inter_64x48", INTER_64X48),
        ("tenbit_64x48", TENBIT_64X48),
        ("c444_66x50", C444_66X50),
        ("mono_64x48", MONO_64X48),
        ("tiles_128x96", TILES_128X96),
    ];
    for (name, hx) in fixtures {
        let data = hex(hx);
        let path = temp_fixture(name, &data);
        let Some((w, h, pix_fmt, profile)) = ffprobe_stream(&ffprobe, &path) else {
            eprintln!("ffprobe_oracle: ffprobe failed on {name}, skipping");
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
            continue;
        };
        let (ctx, mut frag) = parse(&data);
        let seq = sequence_header(&frag).expect("sequence header");
        let cbs_w = i32::from(seq.max_frame_width_minus_1) + 1;
        let cbs_h = i32::from(seq.max_frame_height_minus_1) + 1;
        assert_eq!(cbs_w, w, "{name}: width");
        assert_eq!(cbs_h, h, "{name}: height");
        assert_eq!(cbs_pix_fmt(&seq), pix_fmt, "{name}: pix_fmt");
        assert_eq!(cbs_profile(&seq), profile, "{name}: profile");

        // The first displayed frame's dimensions must match ffprobe's.
        let frames = frame_headers(&frag);
        let first = frames.first().expect("frame header");
        assert_eq!(
            i32::from(first.frame_width_minus_1) + 1,
            w,
            "{name}: frame width"
        );
        assert_eq!(
            i32::from(first.frame_height_minus_1) + 1,
            h,
            "{name}: frame height"
        );

        lavf_cbs_fragment_free(&mut frag);
        close_ctx(ctx);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

// ---------------------------------------------------------------------------
// extra coverage: av_clip_uintp2, redundant frame headers, operating point
// ---------------------------------------------------------------------------

/// Reference `cbs_av1_write_leb128` encoder (test-side oracle).
fn enc_leb128(value: u64) -> Vec<u8> {
    let len = (av_log2(value as u32) + 7) / 7;
    let mut out = Vec::new();
    for i in 0..len {
        let mut byte = ((value >> (7 * i)) & 0x7f) as u8;
        if i < len - 1 {
            byte |= 0x80;
        }
        out.push(byte);
    }
    out
}

#[test]
fn av_clip_uintp2_known() {
    // av_clip_uintp2 saturates (negative -> 0, too large -> mask); it does
    // not wrap.  The C helper is `(~a) >> 31 & mask` on the out-of-range
    // branch.
    assert_eq!(av_clip_uintp2(0, 8), 0);
    assert_eq!(av_clip_uintp2(200, 8), 200);
    assert_eq!(av_clip_uintp2(255, 8), 255);
    assert_eq!(av_clip_uintp2(256, 8), 255);
    assert_eq!(av_clip_uintp2(300, 8), 255);
    assert_eq!(av_clip_uintp2(-1, 8), 0);
    assert_eq!(av_clip_uintp2(-256, 8), 0);
    assert_eq!(av_clip_uintp2(i32::MAX, 8), 255);
    assert_eq!(av_clip_uintp2(i32::MIN, 8), 0);
    assert_eq!(av_clip_uintp2(0x1_0000, 16), 0xffff);
    assert_eq!(av_clip_uintp2(5, 32), 5);
    assert_eq!(av_clip_uintp2(-5, 32), 0);
}

#[test]
fn uvlc_leb128_ns_edge_cases() {
    // uvlc: 32 zero bits are rejected (standard vs libaom conflict).
    let mut g = GetBitContext::init_get_bits(&[0u8; 8]);
    let mut v = 0u32;
    assert_eq!(
        cbs_av1_read_uvlc(&mut g, "k", &mut v, 0, u32::MAX),
        AVERROR_INVALIDDATA
    );
    // uvlc: truncated code.
    let mut g = GetBitContext::init_get_bits(&[0x00u8]);
    assert_eq!(
        cbs_av1_read_uvlc(&mut g, "k", &mut v, 0, u32::MAX),
        AVERROR_INVALIDDATA
    );
    // uvlc: out of range.
    let mut g = GetBitContext::init_get_bits(&[0x80u8]);
    assert_eq!(
        cbs_av1_read_uvlc(&mut g, "k", &mut v, 1, 2),
        AVERROR_INVALIDDATA
    );

    // leb128: eight continuation bytes decode to 0 (the C loop exits after
    // 8 bytes without a terminating byte).
    let mut g = GetBitContext::init_get_bits(&[0x80u8; 8]);
    let mut w = 0u64;
    assert_eq!(cbs_av1_read_leb128(&mut g, "k", &mut w), 0);
    assert_eq!(w, 0);
    // leb128: 56 payload bits exceed u32::MAX.
    let mut g = GetBitContext::init_get_bits(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]);
    assert_eq!(
        cbs_av1_read_leb128(&mut g, "k", &mut w),
        AVERROR_INVALIDDATA
    );
    // leb128: truncated.
    let mut g = GetBitContext::init_get_bits(&[0x80u8]);
    assert_eq!(
        cbs_av1_read_leb128(&mut g, "k", &mut w),
        AVERROR_INVALIDDATA
    );

    // ns(1) consumes zero bits and yields 0.
    let mut g = GetBitContext::init_get_bits(&[0xffu8]);
    let mut v = 99u32;
    assert_eq!(cbs_av1_read_ns(&mut g, 1, "k", &mut v), 0);
    assert_eq!(v, 0);
    assert_eq!(g.get_bits_count(), 0);
    // ns(3): "0"->0, "10"->1, "11"->2.
    for (bits, want) in [(0x00u8, 0u32), (0x80, 1), (0xc0, 2)] {
        let arr = [bits];
        let mut g = GetBitContext::init_get_bits(&arr);
        assert_eq!(cbs_av1_read_ns(&mut g, 3, "k", &mut v), 0);
        assert_eq!(v, want);
    }
    // ns(0) is an av_assert0.
    let mut g = GetBitContext::init_get_bits(&[0u8]);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cbs_av1_read_ns(&mut g, 0, "k", &mut v)
    }));
    assert!(r.is_err());

    // subexp: range_max < 8 trips the read_increment assert.
    let mut g = GetBitContext::init_get_bits(&[0u8]);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cbs_av1_read_subexp(&mut g, 7, "k", &mut v)
    }));
    assert!(r.is_err());
}

#[test]
fn redundant_frame_header_obu() {
    // Parse key_64x48 to capture the last frame header bits, then re-emit
    // them as a FRAME_HEADER OBU followed by a REDUNDANT_FRAME_HEADER OBU:
    // the redundant path re-reads the stored bits and verifies equality.
    let data = hex(KEY_64X48);
    let (ctx, mut frag) = parse(&data);
    let av1ctx = ctx
        .priv_data_as::<CodedBitstreamAV1Context>()
        .expect("priv");
    let n_bits = av1ctx.frame_header_size;
    let fh_bytes = av1ctx.frame_header.clone();
    assert!(n_bits > 0);
    assert_eq!(fh_bytes.len(), (n_bits + 7) / 8);
    assert!(av1ctx.frame_header_ref.is_some());
    drop(av1ctx);
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);

    // Rebuild the payload: frame header bits + trailing bits.
    let full = n_bits / 8;
    let rem = n_bits % 8;
    let mut payload = fh_bytes[..full].to_vec();
    if rem == 0 {
        payload.push(0x80);
    } else {
        let keep = 0xffu8 << (8 - rem);
        let one = 1u8 << (7 - rem);
        payload.push((fh_bytes[full] & keep) | one);
    }

    let mut fh_obu = vec![0x1a]; // FRAME_HEADER, has_size
    fh_obu.extend_from_slice(&enc_leb128(payload.len() as u64));
    fh_obu.extend_from_slice(&payload);
    let mut rf_obu = vec![0x3a]; // REDUNDANT_FRAME_HEADER, has_size
    rf_obu.extend_from_slice(&enc_leb128(payload.len() as u64));
    rf_obu.extend_from_slice(&payload);

    // TD + SEQ + FRAME_HEADER: seen_frame_header becomes 1.
    let mut first = hex("1200");
    first.extend_from_slice(&data[2..14]); // the sequence header OBU
    first.extend_from_slice(&fh_obu);
    let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let err = lavf_cbs_read(&mut ctx, &mut frag, None, &first);
    assert_eq!(err, 0);
    assert_eq!(frag.nb_units, 3);
    let av1ctx = ctx
        .priv_data_as::<CodedBitstreamAV1Context>()
        .unwrap();
    assert_eq!(av1ctx.seen_frame_header, 1);
    assert_eq!(av1ctx.frame_header_size, n_bits);
    assert!(av1ctx.frame_header_ref.is_some());

    // The redundant OBU verifies bit-for-bit.
    let mut frag = CodedBitstreamFragment::default();
    let err = lavf_cbs_read(&mut ctx, &mut frag, None, &rf_obu);
    assert_eq!(err, 0);
    assert_eq!(frag.nb_units, 1);
    assert!(frag.units[0].content_as::<AV1RawOBU>().is_some());

    // A single flipped bit is rejected.
    let mut bad = rf_obu.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x01;
    let mut frag = CodedBitstreamFragment::default();
    let err = lavf_cbs_read(&mut ctx, &mut frag, None, &bad);
    assert_eq!(err, AVERROR_INVALIDDATA);

    // A non-redundant repeated frame header is rejected.
    let mut frag = CodedBitstreamFragment::default();
    let err = lavf_cbs_read(&mut ctx, &mut frag, None, &fh_obu);
    assert_eq!(err, AVERROR_INVALIDDATA);

    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}

#[test]
fn operating_point_drop_eagain() {
    // TD with extension flag: temporal_id 1, spatial_id 0.
    let data = hex("162000");
    let (frag, err) = {
        let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        let err = lavf_cbs_read(&mut ctx, &mut frag, None, &data);
        (frag, err)
    };
    assert_eq!(err, 0);
    assert_eq!(frag.nb_units, 1);
    let obu = frag.units[0].content_as::<AV1RawOBU>().unwrap();
    assert_eq!(obu.header.obu_type, 2);
    assert_eq!(obu.header.obu_extension_flag, 1);
    assert_eq!(obu.header.temporal_id, 1);
    assert_eq!(obu.header.spatial_id, 0);
    assert_eq!(obu.obu_size, 0);

    // With operating_point_idc selecting only temporal layer 0, a
    // non-TD/SEQ OBU whose extension header is not in the operating point
    // is dropped with EAGAIN (the generic layer skips decomposition).  A
    // FRAME_HEADER OBU with temporal_id 1 and an empty payload: the EAGAIN
    // check runs before the payload is parsed.
    let drop_data = hex("1e2000");
    let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
    ctx.priv_data_as_mut::<CodedBitstreamAV1Context>()
        .unwrap()
        .operating_point_idc = 1;
    let mut frag = CodedBitstreamFragment::default();
    let err = lavf_cbs_read(&mut ctx, &mut frag, None, &drop_data);
    assert_eq!(err, 0);
    assert_eq!(frag.nb_units, 1);
    assert!(frag.units[0].content_as::<AV1RawOBU>().is_none());
    close_ctx(ctx);
}

#[test]
fn obu_without_size_field() {
    // Sequence header OBU without a size field: obu_size = rest of fragment.
    let mut data = hex("08");
    data.extend_from_slice(&hex("00000002aff79b5f2008"));
    let mut ctx = lavf_cbs_init(AV_CODEC_ID_AV1, None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let err = lavf_cbs_read(&mut ctx, &mut frag, None, &data);
    assert_eq!(err, 0);
    assert_eq!(frag.nb_units, 1);
    let obu = frag.units[0].content_as::<AV1RawOBU>().unwrap();
    assert_eq!(obu.header.obu_has_size_field, 0);
    assert_eq!(obu.obu_size, 10);
    assert!(matches!(obu.obu, AV1RawOBUContent::SequenceHeader(_)));
    lavf_cbs_fragment_free(&mut frag);
    close_ctx(ctx);
}
