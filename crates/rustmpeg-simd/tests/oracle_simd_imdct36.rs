//! External oracle: exhaustive differential tests against the **compiled C
//! reference** (`libavcodec/mpegaudiodsp_template.c`, float path, verbatim
//! `imdct36` / `ff_imdct36_blocks` + `mpadsp_init_tabs` window generation).
//!
//! The golden hashes below were produced by compiling the C reference with
//! `gcc -O2 -ffp-contract=off` (ucrt64) and running a deterministic LCG
//! harness. Each case hashes `out || buf || in` with FNV-1a-64 (offset basis
//! 1469598103934665603, the exact constant used by the harness). The Rust
//! scalar reference must reproduce every hash bit-for-bit; the SIMD kernels
//! must reproduce the scalar's `out`/`buf` bit-for-bit (they intentionally do
//! not write `in` back, matching the upstream asm).
//!
//! INPUTS ARE FINITE f32 (full exponent range 0..254, denormals included).
//! NaN/Inf payload propagation is compiler-optimization dependent — the C
//! reference itself hashes differently at -O0 vs -O2 — so NaN/Inf inputs
//! cannot be part of a bit-exact cross-compiler oracle. NaN/Inf handling is
//! covered separately by a tolerant test in the module.
//!
//! Coverage:
//!   * single-block: all 8 windows x {finite random, audio-like} x 40 vectors
//!   * blocks driver: 17 counts (0..64, all tails) x switch_point x
//!     block_type x {finite random, audio-like}
//!   * four-block group: switch_point x block_type x {finite random,
//!     audio-like} x 40 vectors
//!
//! Run with `cargo test -p rustmpeg-simd --test oracle_simd_imdct36`.

use rustmpeg_simd::imdct36::{
    four_imdct36_scalar, imdct36_blocks, imdct36_blocks_scalar, imdct36_scalar, mdct_win_float,
    mdct_win_sse, SBLIMIT,
};

/// FNV-1a 64 with the harness's exact offset basis.
const FNV_OFFSET: u64 = 1469598103934665603;
const FNV_PRIME: u64 = 1099511628211;

fn fnv1a(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn hash_f32s(h: u64, v: &[f32]) -> u64 {
    // x86 is little-endian; hash the raw bit patterns.
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for &x in v {
        bytes.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    fnv1a(h, &bytes)
}

/// Deterministic LCG identical to the C harness.
struct Lcg(u32);
impl Lcg {
    fn new() -> Self {
        Lcg(0)
    }
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    fn bits(&mut self) -> f32 {
        // Finite f32 only (see the C harness): NaN/Inf payload propagation is
        // compiler-optimization dependent, so the bit-exact oracle uses finite
        // inputs. Full exponent range 0..254 (denormals included).
        let u = self.next();
        let exp = ((u >> 23) & 0xFF) % 255;
        f32::from_bits((u & 0x807F_FFFF) | (exp << 23))
    }
    fn audio(&mut self) -> f32 {
        let v = (self.next() % 2049) as i32 - 1024;
        v as f32 / 256.0
    }
}

fn parse_hashes(s: &str) -> Vec<u64> {
    s.lines()
        .map(|l| u64::from_str_radix(l.trim(), 16).unwrap())
        .collect()
}

/// Bit-exact f32 slice comparison (NaN-safe: compares raw bit patterns).
fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn assert_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert!(bits_eq(a, b), "{ctx}");
}

/// Advance a fresh LCG by `n` steps (used to reach the C harness's global
/// LCG state at the start of each section).
fn lcg_fast_forward(n: usize) -> Lcg {
    let mut l = Lcg::new();
    for _ in 0..n {
        l.next();
    }
    l
}

/// LCG state at the start of the C harness's blocks section (after the 640
/// single-block cases, each consuming 18 + 80 + 576 = 674 LCG steps).
fn lcg_after_single() -> Lcg {
    lcg_fast_forward(640 * 674)
}

/// LCG state at the start of the C harness's four-block section (after the
/// single and blocks sections).
fn lcg_after_blocks() -> Lcg {
    let mut l = lcg_after_single();
    let counts = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64];
    for &count in &counts {
        for _ in 0..16 {
            let n = (18 * count + 8) + (18 * count + 128) + (18 * SBLIMIT + count + 8);
            for _ in 0..n {
                l.next();
            }
        }
    }
    l
}

// ---------------------------------------------------------------------------
// Golden hashes from the compiled C reference (release/9.1, finite inputs).
// ---------------------------------------------------------------------------

const SINGLE_HASHES: &str = "90843b7d3157575a
8076c847f10044b9
9c5f653f4d82a795
4edc9d981dde9308
3f8fb629e373069f
27d6afd11f4807f7
155a021024bb5645
7442881c35c32e37
20bbe573864ec678
62a8192413ec65c7
842df09a2ec116a7
b9b01c663b5b3bf6
d179700781bd3fa3
3ad1b3e7cb05aa59
59c965c38d498fb7
9bb5799e0e096874
56ef2063a35045ee
866b51be7da4a85f
4face38442a06831
df3b27648e47d538
d3ed4c0bcddb3bd9
0935b7077b431d71
d01debb996acbbf9
dce951d30ebb5e06
702e3502c4e655ca
d28bd6c0b02eb6f8
5f693950c0b9a3f4
6b31ada9a8400080
35072875c3f62317
51ab198fe03c04a0
763a6ebfbb3dd56b
9bea8d22b4d6bec9
668dccd045b71807
9d350c6b1e7430fd
beb976def393eaf5
06b59993109d3734
bf6d095ce5fa15eb
fdaaaa653722d1ad
928e22cbef4c4b81
5d4275f1899385ad
a598cafb15035148
0286f4e9af3b0bff
579cf9582b5ad8be
4614c91ef0aebfa4
995dd267e494774d
80696ae4b1fe91d6
c0715670e20efc7c
d9df3bd5d3f3be24
869d875aa6b25d99
c0b081289a586607
a4f9d5f2fd5f4154
8e468f1403cb1b83
07f28d71c48c400e
14053bac905f4707
73d614a5bdb0b349
7da454175569eea7
b8565cd2d0e41fe4
54d967967087694b
74611e25d3475925
a5c797114889028b
b1ee007e7fb036da
b0d8cd0c2b091de1
ed82b10b45b0a0cc
7bbd492ddcb936bf
f0edb358e088c65b
96c9bf3898563f4f
2268fa668ced2f13
545e6c40b47d6983
a79fbb1fe8508073
43608d05b7aa5dfb
1546f585002b25ea
b2527575289a9241
0daa816218456d23
e455ca76df466c49
031254eea5e1667a
3beffb965e1826ea
b32b00f97a1f5d62
b3e6509ac9cb0eb7
f9e0fbeb9f1a19ed
e0c5d30ab3ddec2f
33e98aa7015b96d8
54a10be86ab67c54
bd9f37add4c85630
cbdcc6b21633f816
77cc15eeb5096753
da81ccee708a18ed
581f3c6f51f3d033
96d367fa8612c8eb
ad2d511ce9afb5fe
0372537404e368be
b0f80b857ed9ab4a
0bad7f58408ea104
ddcefe140a0a48ec
7dd63d48e96124cd
32e8c00ecae52df7
6745e004370679e6
b90a748cea6a85c4
7c3e4ee210698281
194920fe5bc906ac
7792f9e1e9e40d21
3cd2e2d5cb7c6e19
cb36560418b8f4a0
5a0616648d76f0f0
20dedf7540653743
7762393df3647461
60100ad69e959c9d
f1a3da4a34fca88a
6e93da616cd85016
921acc9352db03fd
4858fcde88fae32e
b45073d11ea55f61
7ded64f2257a0eb2
c07e72a161ffc8e3
4b1d7f24f4f28911
92025409afb40683
3a19bcd6c4e9273e
fac8894acb4dc6d3
dfa3c4f493796c2a
6ad65a0e525f7def
ca81ebeacea34e9a
21201b2aba97d02b
5ea3f73fb311d932
7349c18e6ee9c9cb
979cbf850c1d3a80
cb89832894f45fa7
5c2c0d8c0f539f4b
b2d26391224b72b9
f86ad176d22640a1
457cd6166bf94364
bf0a884a0cbd60c9
380cfd549c482dd0
1c3f548285d3a184
8e103917c58447b6
03f9dbb0f977abfa
d3a55bb73b5ab10a
f81048ae7a01c517
5c543994bc6e516f
96e7eb3a5735342d
f6f5885cda19a6f6
b82680234d1040f1
02eee4267b68be82
d0dd5647410c8315
8bd2b23d9b341ff9
1f2e82616c993fdb
a341363965c29a0c
9f44ab8911f308e6
21d133308f352544
8911bb1d3d7fc8b3
884274dfc2524ef3
423cf847b8e0792b
38659904854f89a5
8c4681143cf6e648
9e7c624a6d2f0e35
e661d0ad7465a899
850a92b086cd758d
17e9b7acc4783d94
f3bec2a4bc249032
1876f1867f5b7648
c45d7ade8f148cae
523482b9889a6234
2f66d97fd312a35f
41acb544f4e3e9b9
06746f5a9689608e
901d6c6e1c38cffe
bd12bf96139dde00
eb00f82345f954c1
4521253236904cd9
bc3cf2d6e06052f6
367c6d2eafc49648
131ff8f32e132526
69f139739e8dbc14
30f061dfdf55f8db
914ea24584b554f6
60f465bb8c27f9de
919c7ace3a15b100
a8ccf07fc04f02ac
afaf607a805b4335
fbdc2bef3ff1578f
632cb462d7001088
2acf758462fd8449
487459ef267a041f
73fc5db682d03a88
11f0913ff03855c5
3ab9d472d3115ec4
12f6e1856f465458
a4fb2733fc03030c
d05b86c0e1f3b285
1a6f1ca3f25f1141
aecdca412d585abc
d7f665daa79f4271
57e41ad6258ba530
3ab9a157ace492ea
989635e7d3cd29ef
455cf33ac8a87ae0
57cbe894c5b8fc36
54d96ee300317cc9
b69ca35c54f9c2af
a2acc19a46849ce9
e16f22c304561e04
fbd97682e7d5fe01
5d479d1aee91c87d
0943ef59ec592760
8e4268328bc8aca0
9ecf92f70fc163fb
5d06fd21604b3d65
1d8a2fbc63a15813
b21f1ce142bbe90b
fba604dab0b4861b
04ff6a3e1fe10e74
4a43db1fc14a403f
eb12e21c73c7580b
80be3030683bacc5
a39f52e5b1a605fa
a26e65776457d7a8
7fc53cecc6d46047
882b53f2815f12f5
1e1e03f01b8a18a9
6137223cbdfcac0b
ded26b138a10796a
893b9e687a818253
b3dc18ee26dc9b33
4492ade1fc2d8ef5
0d48c2874b1a5b3c
1070aaa93383546d
004669089cfa3109
ae14cc3c53d701f8
f05e0ccb745d1b30
a56da090493d702b
3f747d450ed96a0d
fcac03939c1c3780
c61fe6c49e922d60
2f93cc83bde07604
e651834731046482
09b5494a4c9a768f
8fb6267fdbf20d43
8ce4a0e59d5b6b47
8f804b8f3b90afb6
4e5e2afe5256ffa2
c20beccfb66e0eae
b9984fa95986844b
ff9b4f647a5f7d95
f74e7569681af563
fb22c67f7ecf14c9
83ce47771c382e4a
d7c8656a98de571b
e9909825a5d9c3dd
42deeab0f192725e
31fa86b9efbd2eeb
a490cbe8502bed48
8b2395c0b30517eb
0dd33effaa4fbbad
2a625d4519f11ac7
cfe04862ea8e6d97
d7cb6da41b39123f
35f6c7706c50805a
f1cb487daf7b35d2
30b12199629724da
4fcde7e227f5e24e
b79dc8088f293de8
08d09d366137c714
30bbc0fddddd8f32
f6a9777542a22425
f731d24c7fea1963
303ea2822b249a65
3ee2e0f82ea07173
f825482fbc2537ce
6acde93e113ad693
14f0b400082d1224
99c28d392271e6a2
1880e4658a205343
0521bf74ca9cd795
deb31d1f6bd65e2c
a4c1947945043c0e
7203c2b682e19cde
e6398e7429b9dd06
0f4b51595f7133a6
74304fb034494495
7b267f986007cf9f
c8bc3133eb6dc8c7
5cf8cd9d9d3c0910
acf6df190c718055
13b6f4b41a919601
9f6d2594a15e66e2
3c56e41744446baf
fbd75762ed394cbf
5fa6d56ca3cd12f2
0dd9f5ae022c3f3b
3a8227059f78dc51
a849fae54b7051e7
23b5adee7362debe
062c4b6b4babf489
9b9b866245a246f0
1543a6b336295027
b9bb3e7f94111ddc
7d9ce8bc4e9cc70b
b93e307a35755588
4d7f9fad8d05ec79
3e723dfbb4e6b7e3
0c6f47139e88b3d5
46d9fe2ca62c3696
256dc43f091338a6
8c8e9f2930133cb5
b5cef8fdfd1dd5d7
0833e3469265e9b6
5e5822620657f28a
0dcbc6e034da1796
898d69bbe6435b2c
7432d50cdf25113c
19a7e8f1bc8f84c1
3fb7b919fc0b2aa6
8895642fbc0ceb32
258a9ac6f67da31a
a62f7a53cecfbf7d
42b0dcf9247242e0
b114e0c59208f929
09c576a8e7a99f8a
7e232ce065c78cdf
1e28632035299927
2c966062e65a9fa3
8bc84fdddc06efd6
acd2b3fb5191277d
ed4a95845782e1cb
6c8bb906bf4d4854
f08bb959e55c6a86
18ff4ecdcea9cab7
1f7b58f0e16558f3
660308d4524c0497
918207690d3f92aa
d48711f294c89e26
6553132f21a627ac
0f0d00971febf010
e6d76d03de6d337e
38db308d975fc6c8
c76e8f0ea16da30b
09e703c9a2741dda
7c9ee2aebe722fda
da690a891c7991f1
042b9bfb311e84ca
770d1f692beb93ce
a7ae074268501503
3ce8c7b7d801697e
2953794cb14b80e0
8a5b12e61dff9444
db2274e09007e4c6
48f67bb2e27576f9
8432058bce1682ad
09c5955207cae7dc
4bb0e81f1d1608b2
9e4e731446824231
59a05f9814d0ed0a
5264fe11dc5846a3
5573a87eb3bb6721
a371edc42bfbc83f
cdf4e2e94cb2b490
74bc4e36b08971ff
da4fa1d8e58c7a45
fc193ee0df5ad4b0
2a8960bd8da821af
7e4187c99b48f662
79e9b51532001688
495dcb6fc34eb4f3
37f6028871d436a0
11a5ee330c339056
a048650451c8a893
a819f93f2c7f174e
342a66c361b756dc
e62fccbd4db230c1
1b397d65eff63deb
c6727de05b8a182c
fb0ae0cca5fee56a
9c3f0fb32cf78d47
2677d0bc8b8c8dbd
f346a281088136fc
9e7e26d1f4fd65bf
10f732510877af19
80efb02e67d3759e
a4b590c6ec80a43c
4e36cabe6a2c51b6
5a01f1984be1a40e
d7ea9c8ca7954495
2ed63839c2a27a39
79a786d29dfff0c8
71824721a41bda12
5c6762e218e67c1e
18344d6b19dd0d0c
922a7935ea30f43f
aba34d2ab3c31469
017fcc3717ecc9bc
de20fb7c1f777499
1a44084ecb77ab6a
f22887b209ea02dc
8f503989149ac3e3
37287f2bd78b53eb
b4f568c21a61bc5c
f2f840bd85dce381
e2220b9b62fcfaa2
1293990920a6d043
d7491df2a17851cb
3629a477980b0c24
daac467b92de1a27
94959a8da3571b79
de4f046d1a8bc6c4
989e66d88e6263bb
853186e9e33f97ac
fd1828f42ab96a9f
beef0f4bbe8bba62
2c4df9af737a9b5a
3c5f9f49c7b902b5
54d8fa393cf3dcfe
f2d4fad3557e8302
277fef4118138fe2
c9f4fbe13ffafc46
4f430c2bd85de398
7baf5d419fbafc07
a081074b298e9211
527daf13858ba907
768f31a8b3e929a6
f7bc9a8c0a5ffe7c
f7a5ca86599042bc
b535f266f7dee80f
9a869468924d4923
7e6d3bace48ebae6
c104cde8d0ca848a
dfa3fed3114a2da3
3d1d76e1bf7deb57
336badc8650b83c9
dcb648674d08cb68
3e71579cc4a920df
55a5be0dc8048c01
d5413a0d6bcd23cf
df2c3055c77a9e31
ea59bcd11332a448
f3b17a35ab44c0dc
17377d0949aaf3e3
bca9e5ab2834939c
4e525f67db82731d
80608e3c70237346
6c25ca37dac2c80d
f54da7fe69a4a703
a22c08d790b6d616
aa9d3760ef278236
860b093244d9a846
bc0764d24e6fdc8d
0e17787ce084a13e
b24ec81b3f61b6bd
237cc91fbf5a00d3
6cbf6dd9d9e801cd
99b1e3f090ec1825
432045cab8b8e124
bc6488bfa6fcaf5a
07a1f5b9fb8f954b
1c0a985580870451
a12101a8e4dd54af
1f0c8f6021933e6a
9a721e8c7d8e2476
8e4456b6e51f42e3
8b6a8d5a5334e969
248b346a739d01ca
e279a93076ed8ea0
dc6af9d58946bee2
8ffd8af6919d88ec
81359b814e21e356
4c89feccf4c48597
628df87000032326
fd7d92eb873fda7d
2db71df6c513fb1e
b68174571f69154f
5946b6bf35fc3545
0559f509618e1c21
63504083168c900e
44766a6873bec0d4
be52436fa17c1a09
ddbf6155b54077dc
e6f2e12bbf779c4f
8113d282e6a0336f
2447022ec22b284c
9c294db9ecc7bf71
6daa8a2451cc2285
7afb4a9ef9d508b7
eeb641381529a798
1d2c5088d504755f
f671c81acd2c2596
f352eae8c7818a7d
cbc9a39a7948add4
d74de5c3c44bc4f3
6961a225cc96565d
4ae55f71a64d9905
360ade765d97bab9
8141500121e389f7
2a7f0970f5e62560
54aec857f4df137c
e90b53ce642de8e0
2f5f427dbb64935d
cb2259642aae5ec9
ec6af415349ed5bf
b1b443555b80014f
f83097a4113a0146
ce368974735d6765
ee1ab0f3b79ab559
f43ed86402fcad9c
c731b765331dce0d
17f251da5a4eb53b
b16799fe7fe9f477
c58e79e74981de00
1735d0310ac2ec29
ebb4a428f524a65b
8a8e07e30e20ab0a
206d1064be1aadea
17af37b9be745007
95099a0b1cda3d56
8ee91ad47d57eaca
55d52eb1de10d3c2
752f4972fb6387ba
2252740d94bce238
d8b09f0860c88e45
bb28d782931b58c0
70b4e9adee6af2ef
ce963d319d68874e
bdb8805fee16933a
940a154fee79c89e
7159bf59ab466e06
2788afbfa221f577
8c24ebf767322492
c7bb79cc8f4c2367
938cc90fb9ba6db9
52dfc0526de15f94
5406c11834fe7715
8f5baaaec3e92d36
6fbf9d14c4d2cb94
7f36878111c86f68
cf79da7972657cc2
9d1d62fa63733add
2a396ea9a0fa8cdf
3a622a5b1b216ebb
121d6d9d6e607153
b3833bdaf06186aa
eea49855cbcdeba5
8ab227c9b0b808e9
c0890fe76bbe0eab
869302d8c356ad70
f24ea8e67b51ca69
54ae708a0ace1178
f59d3d881fd71268
e8ec20443b9e410b
ce66985c48e505e3
7f85afa509475af7
b1204edbb90e8789
d508e37eb65af3a5
37d3bc2f5821e723
ad1db7a0c03191c5
55f9d1b4cddc5dfb
28841089825875bd
21e8bdafa670a206
0302bce4fe1d95ac
e214eaea19462457
b7552aec9c9faedd
a490c40f04173e1d
50703f49bfec8916
9ab422a8e04a020a
f3eae285a59e108c
32653e2186037c2b
275fe42d5a7a0c3f
9aeb915ee2bf0bd7
08eb231d70e7a1e0
02c21705b83b8e8e
847731329f332403
d507def699c81c59
3f5543744d198b2b
4b9698f7f5a5e07d
e856e1603c6af538
0c0ada9312bde07f
7e543ae18aeda009
c5de8547d70a9d94
78fd72dc06d993b4
db0d6d48bf5d6250
988726e89a3b8a8f
e62134deee40cb1f
3ac60bb72a08b33b
9ad90ea6f04b006e
b2b2dd1604c74003
85551d45778d2e48
1c43eff8ed4ff857
7c79618bd900a9a3
10250e263181f389
1928a10432a24273
cc3285fd04a667e2
cc718763492f11df
6ef6e17ae32f8fb0
0af396c2f07b4ea5
6273e2e38a85fde7
8c4a3a1a52ac8013
6c02c885ec164081
e1e56282af88ae6c
0991cbc8c15369bc
19783617ada3ec97
976b5fd4435d2d12
d12b4e1e9b8de894
fdc55872350ae126
f35794a52f754118
2780028c555c971f
9dd5a1e6f400482e
0685a50ea1b0238e
9723dae3fef2ed45
e0565c047d2f44a7
92802c88202fcbf7
2f4c0dd8830cb6ae
ea7445d6558b8fbf
09ef17e83a91c1b4
234ce6097121a813
ac34b6cbd5f8421d
70a15d44bc28ab2c
aff371e4dcd34834
14bf1c59e11ffbee
8dcbb345b76a1834
18659d7d6e7a4288
79ec1f3033079c3b
1d592f4eec56d774
970b275c27426e7f
a34324ae23a0fc80
094e13d3d6854aff
efd640ed67d997e4
2ae7713f3fb7ceff
7bcc0d1961de7878
3aaae7d36e9a9960
1fd024239dbdbf07
1443e58644ff5ecb
96c1facdbf6c783c
2e82c2cad06290f5
26fa46b697766b4b
1df84d746294a156
7679e6030d857224
5be60c07542e6c5e
a58d19cbad82bd6c
3150a64da7ba7c27
5d3f1ec01de116d1
9ba23482dd8ff85a
7e9cd8e8bccf9bf1
6eecbdbaef3156e6
b917cfe0325bff17
c2f28f280d6c36f6";
const BLOCKS_HASHES: &str = "73f6b9a633f24839
d4d352ef792c5a2d
a6862272ffcc8b75
c1932741c09b34e9
c9472d7fd4995473
fb26a7fd51f6ae1f
138f7ec5addebece
e54ca2512aad37d6
88681f5305fc82d6
e02a36168afdfbb2
8c9aa70b589ca4ab
1648573b966adc90
a06df85388630809
ecc4f5524c03f127
d25a70d74cb97952
16e27e435fb34330
0b9b5567413a452d
3ee8c716d9879e58
28aa1e0358ee52ed
814d979351b0a1a4
cb021dbfe048c5dd
d2bf82f87a98d350
5a9ed2d6da22ddf3
2d005ac49ee401a6
fddb9f2d1f04605b
3dc6a85583efda8d
49449c57727235a0
c6eea9239bf19df1
cf97e145702d9d6e
08fa0a93780e4c2a
d697c23d6433a6cc
1ac4618f963b92d4
7f52bbc3accd78fe
5af2dd571431fe8a
3be10cad850a885d
28d85e0ff7a9724e
b2316ca3c31e0454
cc1f0f5496b85a55
1072c05d9dee0b5d
ea4cf748efc649ff
64fa881e04058775
6c4e35fce9ea5c2d
2276edf5d01037f6
e6ff59e5435108b1
d01ba6ec695136c7
91c82fcf1ec9e81f
621f7c8ce4b6f41f
8feedc637710de29
4e0886b71db5d3c0
c83715852c8d20f8
72978ad6e8164f9d
5afdd8c29c455fa5
a9be357c6217089a
775740d4d8350fe9
d9c2c8a3f93f4690
ca19924abcbaf512
950af9dd406191bc
a4d04ba7522cd15b
a6d570947826e8f8
4bd9596864c2064b
f724b22275926732
8625799178b56ea1
64d30fe6aa0eda4f
9a32fe1489856051
4b77e5d11a13b703
5f527b43fb56f158
47251b3458ef368f
416efff90540b588
e73111d34fbe2291
1c5f50a6599cd221
7c5d67e013b2809b
e9ff210b686e136a
539000c8292a2bb5
b6f3a96e454983e2
ee1dfc8012b80874
5be05e5a6a05b824
2473aa03caf24df9
b887ea2903cf407c
19abe26ee40e752a
fd0b358f671fb69e
b767a9946cde85bf
b2f3c234e9305f59
fbc4466e2c5dd605
ac4b09d9a61b39cf
e5122049fe4ab1b3
75d4d60512afbe79
9598a3ef87ad0e11
2d74418abed6a1a2
fe71a7f3e002df33
ffcb5e28e50ee09c
2b8c364ee2b3fcdd
5403a9778c8bc26f
bf42abd7ea894735
64341125efa4c2d0
950eb356784f1b98
54b9482433c5e3ca
2a3f3e2e6278a0aa
038d6931e46c3bc2
337a5a115695c302
7570b3a01eadb7f3
b358893c8b7d7251
bdc65ce60f80ae3b
711f9475c9ca48c6
827be66a4eddf753
432e2fc7df827a3e
76200fb026ae1947
bcaf417746a1b403
dc23cb6e1710b12f
9f137a064b9e412e
471b00fd16789547
e803ddca29349c89
90251b975edd097a
3747542e6c7de890
d4bc7c356dd98785
f309a84c47a3b0f8
6c3fa0018bef96f1
407a5c23d2f199f0
88bb24478dab2fff
57f558424a97feda
6860977ea5fee0c9
f81794ccf721db46
85473cf53c6de08b
fbf577bec86e40d2
2c5c155328442b14
ea03aebad9be7c10
7c285ff49d035022
2eb9e452e6062bc3
3727904483b67264
a9d3547e6d7a3fc8
fb5519c5e4693ca5
9d5fd8e9e19a9023
5461803ebe87e982
303717bb7741a81f
856c2b395ccc77e9
7e16fa71ca5a7ecc
560b74047d5bd0a0
97dd965b2a893155
46ab63253c892511
4fb345e14f21774b
5cca3d9e25827842
a19e7392fef71a29
3721315af0830532
bf348c3d3606ec89
8a26b2eadb88f5b2
c8068ed4359465b4
669c5a906ea4a4c4
88c05382bd4e0caa
0b8cc94c2e7b6139
896ce6c371e492ad
5afcfa82276c91ad
c62c228c04d5bec7
7ddadb42a891e47c
fe94d5910820df3d
b5124b06c5b5ac54
d0101563f242510f
747cc3fd1e83e2cb
cf03924273f5f14b
f6ca2183212e99ad
8eacb198d88434c0
7be76abe306d86b8
d6f7e7be29d61bce
b9e7180e1f2a54e3
938f463b83c3d2f1
e0663dede23fcb70
c28d9cd00efa51d2
98b9aa25025e54e4
86ab76327f40a3d5
2c68d1a8aa43b11c
8b01f5d53d82a0b2
a498f081e9f81926
06da8ba84cf47e74
066d1c1f72149aed
0f5878496c6ddb8d
9c30385acaa624ed
7a725c0705cd2aef
4389fe2f665c2489
f1bf21a8512a1d33
cb4597cf3ef96da2
7ea7c0aa50ff6c8f
415d52a04576b02a
9b148b041ad33073
dc461b3c96a0f22b
669d3368ea4ffc36
16584b2254019886
39140eb5f597319e
f51a27b8f691af1d
401c58da481c56e5
37680ae21e11128e
40f1c8464cee34cd
29de0233f3f1b828
d8de8af7f3f02ec4
b38558f5d840194d
553103be02eb156e
92940c318b4f864e
23aa5e7c75910171
32e830bdd98a4b7e
3d14a15ae8d2473a
3de402f39925acbe
7702ada6e0e84fd4
e35bb1dfaafb39a2
74aca3246159c9dd
1e958466ecc40d28
6cb86f4e1727aa97
fbf8a68ade8d3eed
175f46eb0295100f
3998d9bc79ad808f
880e88d52b4b438a
f32a1d83121cec72
2f8b6c398391b4ef
8758bd36ad06cc22
76f0ca43700d3075
22be007aedb7f8b6
78f079be311a795e
4f368a990f7841ee
9c7a8d666c20f57e
c082becde9197c8d
ca43b8de81b68cd6
213e63a0e9c459fc
429fefb51b61356a
096d70bc209a9a15
5bd3315ce83f3835
f2753673daefd47d
0ede7ccd9cfdce41
84092bb23334824e
0fd0c8ba9a80144f
4eb9771e47e45ddc
e4073ce5298040ed
2e7e63267f36d86a
290d7ee2676b8bcd
bd87d0e4b5c257f4
aebe05ace3cc2aba
67c11bc155a0a88c
e5722e92fc08818a
cf07ebab180ef555
7d67e1fb25b7ed40
ba7aaeac583725b1
9232dd1f40950686
b75590c9693dbdfa
be8ac3892a36ba39
9b10c919eef03946
f7fcb19e845557f6
2f806e488768da8a
7bab4f50ee146862
0d3780164c47e57d
1d77629e449c2dab
943ab76e97bba8d7
69af21d02acf52c6
55fc8d5cbafa2afe
149359ff1fd9487d
3fe82092d6660ef5
c38de0b340dcd6d5
9af98d6fe13d084c
33faf8a4627fd190
d7e8ee1e2a69f83b
4251dd0bcfcec851
08e07eb358e43940
5db46900264e402a
18fa6c1483e99044
e8dfdc6f66b99fda
c591729871963031
3e9c845bf3ca80ae
1ede99ad47550934
4166ffe5ec55ac1c
81c7461e583d2ec9
da5d5462a17ddccb
dc9235e049b0a80c
23ef958acede9381
9d9701f4ff45fa8c
22777518ef494f7f
bc437910155929d3
2ca42d981a3fe76c
fa1494c4cd156827";
const FOUR_HASHES: &str = "33df0c67d97faaa7
f66995728a29932a
fe0cbb17769dcacf
5ec683b2fa3031d6
a2dcb9561f603d13
5eb1832e0639971e
1765d10158f0f632
6da0ac1a1a4b4feb
45370cd84fb151a6
3b9df5468eb6e719
17f40cce2677fb41
b68c7d36dcaa7a19
475bc2e1191ac207
a5b99302908ad50c
6f4f65a1f2be86ac
af7856aa3a86798e
d68a3d3abf92bdd9
6cb74ad21241df4f
fa522222ed06b678
f6b52da0c3d7685a
92a95897bebb760f
5d2dfd54f3272633
f8ca3143178faf46
643055815f5e5704
ef85ae2898475a50
c010404e671ec537
1d0d0faf6430a964
0a76efe260629019
700ecbbd371c6ba4
7a4ea80539be78ab
055fc9c215dc8a38
88bb3f2076e5263a
6783e51bff7f90d9
2683546b16a1babd
5470adf2bf80a6b2
b7d54d0fe440d1de
67626bf66d60c856
065b88b896a45313
489f570e26d10b18
74426c06526d0b6c
c856a6aafba411ea
59f3a5a2826a6f8f
38f36d6f1b59d51c
313e3633ea1fb48a
eefb3eacbafda2c4
465564a987b6350c
2ebd4d879d56b2f6
b82d67622b07858c
80b2fd3cf0223fd5
e679941e871cebc7
94bf9edd42777470
eddc161a2c874d33
abd072dcd0085e46
baf7943a7eab3bd5
b5f26cce427beaaf
0668c2c1304da25c
9cf821a13e7624f9
8f54f0e4ac85c93c
d112788d32140e40
54a752b28b10d770
061a6d9fae68208c
4cad55d2744f836e
01ca905fdeaee404
62ae697e72b636aa
46b93567124f9240
0b770665c9637a9e
3a64c8eb00104a26
4bcdf501a0e01fee
50b9b7c839eaa065
f7c6f1a3846a2c7b
9d2f9e2b4654a7f9
52afb668c03427b1
606c2191091f7ebb
9844cf5d5091f65d
76000a1e4534e7ee
e3873b3b8da3c091
4259201a13705112
b2f0d269ace055ec
d2b2180e79a18635
6d89baf3227aa750
cbb779534c775b43
ef302c90fbff7521
e13f2a619c11e4a9
c7b2d2bce6ae7276
48e438da070f46ad
43a03644f91630a8
0c2c9a2454c5476d
8cae03e59710fa1b
f3217d803f11290e
697f303c751c3200
1414146810398c60
4927515ce007a9a2
1eb38e301aeedcef
85fc36bbbafa522e
2bfe89671c0fa7f1
65122fd2c6af9f31
ac733768546b7f78
f86a5c5d5fc60dc6
c811d9f13e321a78
b377cca952ca6052
1a89dc2843743fb3
ac4f986e9a2d4279
f2109751c6e67dc8
8e55b9bc134480fb
542c359447184c20
695e08b03fc8a883
2a54fb551a27bf5a
1ea10a220cd2eae5
6f0052717a46b320
61eb3d9ac8cd27a9
78e395eebca0c31d
8b23ee1145ded8bb
bba40e21ed8bbc03
2e6d66afb12d5748
189e4583a1db295b
f5d33c1aadf2578f
9711900decdcb273
d2c63e808c167e4f
16a1ff43bb9178ac
d514fb9ca2a0f894
8cd07faa0bda5e4f
4e6200a7808546eb
3dee60f783be506a
8e2077640129a99c
79d9b82665f4b0d9
6146ffcb6eb92d85
ad2cc8cd1ef57b5b
fa6e1304144bf420
bcad97737b6ff798
2034011db6a21381
64233a455eb9401b
347a90f9ec008ec8
2fd19718c31946c1
02e3e0240b6fb8c7
e598ca0444fdc418
302cd370678936be
24ff8398e4c4d2b0
05e106b3b04aecbf
d0dbbff3efb65588
012ace5f66719287
fd635b3a17a0d6b6
afd33e6025b42904
03f507e586985ec4
7078a2e4ff60a3a5
4d782800610dbe65
e88e1c6780859eb0
aa825edcf354e716
c9e37e0e14f8bb68
6867eb44af798d2c
7ec4c11335d537c2
d84b6da39899a532
03f2f766b37594d9
5c88ad9bbbbe41a1
6172c554ed7556bc
c58707f5c1012fe5
1217fe622a7f8105
7514240de272513c
4425f3b402fac5bc
c5f688be503de1dd
f7770fda9d505af5
67c9f9a197d07855
52beb935ebbc72f3
8495240b67bb9be5
f99b6d92039000b3
269780946f1a9ab2
164b6d1994f65ed6
4acbb562d3cb93a2
7e28791f49aea6fe
056efb48d2d43678
90866ccaba7a4e07
71cddd68f20d6fc3
986b94a259031ecd
d63d12a574afd9c6
6e7f29ac3ad168fa
bb8581c74e207752
36f98a1073705a6c
c1ab266754ac5632
d39fde7c38329bd1
8576772b476e2be8
d054aec8cd2d8ea8
2404cfeaf0215d96
226c3ad580e822a8
c4cd5a53058afccc
1836b0dedae53461
a670df638e32dab0
39dff555e8037a10
2321c63d4a0921d6
a89c356ff10f6fc3
a6f7d69740ada113
f6737c3595eef4b0
0f668e008d4f87d0
7f4f6332ab521133
eea9c49927927a6e
075224dde8ff2ede
60e8df365dfb3f95
21e2b272309ef79d
30eb57517bf09b04
50c9d47499d2243d
bca5e56a39261e49
40eb2385876d7fe2
a3c827363fa16f18
8adad5a4d423209a
de77e4e4c3ba6508
5b1cda7bcd7a336f
eb6f95e69721d7b4
df79e7c8537aed41
a14b973fe78ab773
22bf35ef1dfc6f89
fb6c6a42459e2b20
39e0ec9954e5fe62
c8dcb0e43e6bb38e
b23df60a6e79c055
900e7fabd01d74a2
784221c6b8d52a3a
ead6fb0a74ee9a9a
f13d5f7dad47ff67
d247b3f1d40bff7d
ca69e0fbb23a243e
2a48ac228588f26e
cfb81a79dd8e95c7
1a9d0fed0aba61d3
8fc913f8b46409f8
0ccb87045d755d88
b0f3eb337e96699b
ca12649b4312b546
c3d0e6c98ec6d8aa
b5562ff86e8c1ccc
5b4e5be3a19b169e
1fe9f41498e7cb85
3d9afb05bd446db8
9160e7a4bb177a98
0906fa386e53ba49
13ab80409afa99d8
9ddb922cb69e85e9
bebe4924e8afe1a2
4592ffaed75546ec
a049c3f8a2614395
e360e766f192709e
bc017ae6e580bbd4
943354308d42a161
6101d9b3c688ebfc
2efaebaff0546f9f
c3fb001a475bdea2
62472dc9881a451d
2aa9d9facf662351
fc5617392ed155f1
21abc22bf3ff1ab5
f7fe5aeeeb344c56
25c6587f79aa63ed
384074c3a4799abe
0d5e456bc7c21375
48b66d7e4715a5f2
3ff7d013c894d8d3
91ef05672a5a886c
42e02f9bd8eafef9
65157488dc774138
3cdd6b4db22ee9fa
8dc63b08507a5fa2
e398792577ad5ac0
0fb0ca8328fa031a
1866b1107bb01cd9
7089d852caa6b2db
d47d47824447fc23
cc384628c7c4ac65
ae89e35807772a69
9e03cb01807f04bb
22f33173b3b1dbfd
de2fec516ffb21b7
d4a277ef57c46b89
42464dbd4b010bc7
29681f53d34a8616
e449b8a22f975323
e70d304251682a8f
35aa15cb1c5088dd
d874ba3f71889c0e
752ae72db8f1afe3
54226f5d21ec5021
b02307a573c5ea71
831e9edaeff66c94
81696c8a598c3391
8e02a7dff5236e0c
591d1a484e0223bf
32e9cba5a95f1308
38197922802d3e46
93ca3b5b55d93b19
119475c3b11220a0
c06371e90cc092fa
edc163cf0c6142c9
b0de29944305bbff
8df7295c6fa3aa73
fe5bd932fb34bbf9
90072ac426b62e85
9b3c3a744880c780
416639f4fd13a3e2
32b2a7bfec97ad63
677245a3269062aa
f7249d6babf1cfab
8a56c00469e336c6
569098774d1af03d
6e0acc68fcb6252f
b85d37cc94b6354c
10fe04593cedecda
a96cabd646334db3
9d1958d9d538c0d3
62fbba821c4be2c4
9f8b9e1856ed992d
d1f33e0b8c1b4c0e
0020389f52e0a4d9
a9af28f4caa53a1b
b7b0a1cab33c3e59
7b3fb44103c4321c
5005a3e2a2c0766e
b21ed8ef4de38209
a87c3175ff37d4bb
a5a41a5d602de8e6
c67b26b644712c12
4257531fda397ce0
e68e4c23664cb090
bc2af3674b421bf1
826abd9af954e3e3
6adfb9f2c2ef4fcc
36ac4aa5252f1c43
486510f033856e6f
1a53d3f0d0e7bd2d
c436aae7f0f914a8
4f8740cff89f08be
68ab5ab2a2507f05
e14314e420ad67ed
2db956d888f6c171
609c9be35d0a5a11
52704372d93d12e5
49e3c81fdecdbd16
00aed5aca9a46894
f8482b2c62764b5e
56cb1f16391b0c4a
3d657408d3e7b87c
7fb0eadde77c57b8
a6eb56855152e479
0e33f0b5368a4553
4f71cc2a69312680
f3d14c448d135c9f
91847a1a5aaa21f7
cc23d5f10e862e1a
e59973bb9eaa3828
6976bef1515ab169
0956be878fcfbe07
f503999f05a2a884
c530ccc183ad610a
361c0ad942637023
a850125aac7f7075
7f0639c69600c054
31b2ff25c84f4e49
e131e7d7e8c92ffb
28a45abe1747c61a
e98fdb7770dff2b6
9fdfe03977a37bb2
30932a03f3082467
29759c38d3a31966
d37ffaf93ca7026d
41f900340b3c0542
4240e0e2a9fd60a6
568f380427ed4c87
a3ce901466a5cca0
6c6a0bd0d5c680ec
e03d05983f4c488d
7bc886c6f3caff98
96a51642f48e2742
7d0dd9819034e9c7
cd6b07a0e5fb9aa4
1b6e28bb8b9ea58d
0fb6fc54cc7c6e8d
4c7258d6fa77adf2
a32bdf4c5384e523
81ca49a1c6e36062
5d96218e6fc6f7c3
f71579158828bbe2
967b7c468650dbaf
0599991fca57aac8
6dc88c75328586ab
5dedd044f61a1cc7
26ff11d4324fc785
aa8a6fd2acd76deb
9d10ffbefb8143e9
f7b98cbe41a4b10e
7b02796306e76ae2
78b5f4e98c4dbac2
d9f5337961a0964f
9074e1abe72925d3
d62749890f3a12fa
a5b8ddedf8de36ef
25f08dc812b055dc
456846c2b7d4b83c
118b2cd3322baec1
e575edf00249b097
08ec5336abf61f8a
3d3a96633b1469ba
34dc9a62e7b95dfd
5feb802a5dcb2c29
4a6a664df832f6c8
303bd5105592ec32
fcec2eb205007b73
9ea22798b8db0a47
ce3f4d8fa3b04cf3
d4eaa4e26431e9c5
5a5ad95ccc6b0598
a1870982fc80fbee
e8164829179b42c0
b5f3872e411dd76c
f2df14a6695fa68a
a4d0a005e1e7a06b
0f9265db7c79734c
b4b6b05ea4d03a5f
c981d5327b823aa0
3e440175b6daa638
26cee8588812a87b
f0d6601b2935331d
4fbff62837652b54
5837f79ba206fc75
d0494d531285b6c8
827a4c750e50f053
bd6f9b6d1116dc57
2222e0b3ceca51bb
5fb6be5698200246
21eaf01450d829bb
b38c715899c65d41
e0e6e1aa34585cea
d496e2ce16590b06
4637ac054fad3524
c77706707450d930
fe93d723761eb07f
25a74b947d0646e8
187c4dc479d5e6e3
59d2ef7d4faa8b78
43f6a053d398dfa2
1a14ef0eb6f9926a
ec503a1aca5bc5c6
f2b85a8265aff231
6bb231710af18601
0c96150612f4304b
5b66ab7cbbd5f111
fe09b202d12405eb
65be754d0cc9a457
c12b0739f2230812
60cc824f4adaa81a
4ce5b4ee5de53120
3d19cdf8ecdcbc3d
06f8e2f6f310849d
dadbb8118f6d0c20
6cfe43fffd098c62
271aeddcaaa5a172
620ba356097b908b
6d2edd9a0f5563a2
084ce89c7e8fdbff
8e39ad7f0395d0a3
4eb8f67bc5358466
4b0348c6ebbdf4ab
56298f02edbc55b5
4d2aeba623a81745
f59d8b54b78ff78e
85d458ae0fb86266
9d9995e6e9b40dc5
c97684d6d12b1617
bc4528deec9cc57a
8145cd6643dbbb62
198358dbe6ac3145
f4e511b88f45eb72
53bb37ee3f6e2242
3198777d222959f3
1a73e99ac9adf0a5
d3baafefc6fee46d
39160b2ccf382908
db2644eeed54be87
3c3cf82635322d9c
c8a0636be8219ad1
bd3cba150ed535c9
3728a96fd781c0d7
eca18db5ca2481d0
d7bb415c275f24b2
3de0caaa9e083fa6
393bbf738b149c9c
9e3393829563fe50
47fe80ac78d7e678
636804fac1bde816
31dee37fe10e5a2a
964feb754ce83f0f
bec6caae04461218
edfe08d53c4254e0
218accb977fb1abe
0e08c9174e0fc938
3beef057caf9affe
fd2bd75a11380e6a
d7dff49d91b4b809
e5c243caea21ae5b
cc9024254968c08a
dce1dceb962e5974
2eb133ec72b7ff4d
0da7404a174ad562
be935909df5d6e09
55500bd288297471
ed86678be090f216
a7a47ddcbb550985
1ab63d9286447a68
4f5efc5088e0a743
8394e4273429595f
e1243e37ac51d3a2
5e6fd861c4131509
884d6be940ffb2d9
617cce55b31b183a
df011a78c7e447f5
c0a9bc49f12b7c00
2505fa1e9448021f
f13db3f4ddfdf53a
9a0853b5f8183d4c
d769ac7c48081ee4
34944b9618740b61
7e1488d743a49809
a3562fbe22db403f
4d7925d29d6df626
44bf4ccdc25826d0
0e769c89a22efa4f
9d6dbe940fb8c6ea
afdef2256ef56c82
c6bb2e3d392a4c2f
209bc3b61f981f03
304459490666ec0b
b2a32084f6c96af6
ed6e8d4905aaa5eb
8c13e76f12835d96
6a153da363895cf6
06586815ba621341
f7e286c74f93c9c5
f397acbc7e97dc3c
5afbd3e669994f25
d5f31fc23bfde4e7
0ada72dfa2e68190
c1c7bda89ccd5418
1f0eb380e9caaf05
28e47312bb303107
65ba5f2f697e798e
174fc4123f805722
49a192b6852f8079
0394bcf45970e8c7
34140de9d7b547ed
528f4d8f35fef6bd
43811c74c16d52b0
4a6b20060b63798f
c448a1880df1cdbd
91bc8f2564887c97
6e3f6118b16d506e
ab6ed8542a065f0e
f5678f5f89f0be61
339436fce07353b4
9e4ae10994143d78
2a3dd664cc4017ba
e7797473a14fcd8c
6656f8d820b61542
e38afc88de2a0b9e
826c731a7329d1cc
af888a391eca8e36
63dfa22bf18b37ea
334548878f4a8579
84be8a81b12bc595
830e0d0577a84413
4cf75fb7d7c23a1d
660eabe2b3e212e2
99e3d11f91da75c4
adec65bee08bffd8
ccef76aca147fe7a
76c66cfce6b6d97a
e7208ae9408dbf67
daf6831b1cbdf65e
8aaf798b0a5fdbfa
03b6c96de153e954
bd5151d6df0a6bb6
22aad18116a152f4
b180063c0827966a
475c3ada741ed71b
0cc9c0cd376e6425
ba3fc7211d88944f
eb7abfeb9ad5fcaf
38eaaee46d9ba5ba
a67876e38329931b
0cd7aab085f60531
a599ae724fa1cd06
eddf295161d9c9c9
444e86360213e565
e8e41ec1d32a192c
5af27f45ee60a4cf
c0dc54a58e1f1eb7
bee00f8af3668faa
d06c4a47ada9946f
094a7a12702a40df
c302e07cede0b354
3b361815865411bd
08a31ed6de0cf7f0
6adac6f19fb4be9d
a28225bd7f443663
5cdbafdcfa510ea8
be50f650ccdead88
4b20047bdce19f38
1d208dd19eb2a5e7
77f20a5cdd9ae3c7
df04b732ffb78f95
501fff9c2408de28
0da9803ff3ad2542
99f61b708c19dce7
6e6a1cdb40efdc36
cba42e15bcf4fedb
bbae5053d580d25a
ac19fb0b6ee6fd1b
c33875e1544ea507
c27cefeb7866ce81
eb280a4f0206ec65
1a59a3ae91b53b16
6740d04ddbdd3225
5d0fda852dbf86cc
82f352b1ba321fd6
d21ac748c4b59703
114025553ca204dd
aeb62a5e08df1fdd
526aea7319fb6396
d892dffbab8c3b71
77d7244358c33b0e
e7f2fe8001f67b4d
d034b1d12cedaad6
438ebc1d119748bf
edcc050e48922163
697fcb934c47bf6e
43ebf65b001c760a
1a7cb1b636dd1956
d03a329303669b3e
06af3a62c5084403
79515294c21fcd69
3ccb477772b8ad6a
c34913ed2757faa5
c6ab1f9bfb1aca23
ad26c66c2385d12f
6196d8a24afbbcd1
e9d7f688c430a23b
f9052cc92a414dd2";

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_single_block_all_windows() {
    let w = mdct_win_float();
    let golden = parse_hashes(SINGLE_HASHES);
    assert_eq!(golden.len(), 8 * 2 * 40);
    let mut lcg = Lcg::new();
    let mut idx = 0usize;
    for win_idx in 0..8 {
        for mode in 0..2 {
            for _it in 0..40 {
                let mut inp = [0f32; 18];
                for v in inp.iter_mut() {
                    *v = if mode == 0 { lcg.bits() } else { lcg.audio() };
                }
                let mut buf = [0f32; 80];
                for v in buf.iter_mut() {
                    *v = lcg.bits();
                }
                let mut out = [0f32; 576];
                for v in out.iter_mut() {
                    *v = lcg.bits();
                }
                // scalar (C semantics: modifies inp in place)
                let mut inp_s = inp;
                let mut buf_s = buf;
                let mut out_s = out;
                imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &w[win_idx]);
                let mut h = FNV_OFFSET;
                h = hash_f32s(h, &out_s);
                h = hash_f32s(h, &buf_s);
                h = hash_f32s(h, &inp_s);
                assert_eq!(h, golden[idx], "single win={win_idx} mode={mode} idx={idx}");
                // SIMD: out/buf must equal the scalar; inp must be untouched.
                #[cfg(target_arch = "x86_64")]
                {
                    macro_rules! check {
                        ($f:path) => {{
                            let mut o = out;
                            let mut b = buf;
                            let i = inp;
                            $f(&mut o, &mut b, &i, &w[win_idx]);
                            assert_bits_eq(&o, &out_s, &format!("single simd out win={win_idx} mode={mode} idx={idx}"));
                            assert_bits_eq(&b, &buf_s, &format!("single simd buf win={win_idx} mode={mode} idx={idx}"));
                            assert_bits_eq(&i, &inp, &format!("single simd inp win={win_idx} mode={mode} idx={idx}"));
                        }};
                    }
                    if std::is_x86_feature_detected!("sse2") { check!(rustmpeg_simd::imdct36::imdct36_sse2); }
                    if std::is_x86_feature_detected!("sse3") { check!(rustmpeg_simd::imdct36::imdct36_sse3); }
                    if std::is_x86_feature_detected!("ssse3") { check!(rustmpeg_simd::imdct36::imdct36_ssse3); }
                    if std::is_x86_feature_detected!("avx") { check!(rustmpeg_simd::imdct36::imdct36_avx); }
                    if std::is_x86_feature_detected!("avx2") { check!(rustmpeg_simd::imdct36::imdct36_avx2); }
                }
                idx += 1;
            }
        }
    }
}

#[test]
fn oracle_blocks_driver_all_tails() {
    let golden = parse_hashes(BLOCKS_HASHES);
    let counts = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64];
    assert_eq!(golden.len(), counts.len() * 2 * 4 * 2);
    let mut lcg = lcg_after_single();
    let mut idx = 0usize;
    for &count in &counts {
        for sw in 0..2 {
            for bt in 0..4 {
                for mode in 0..2 {
                    let nin = 18 * count + 8;
                    let nbuf = 18 * count + 128;
                    let nout = 18 * SBLIMIT + count + 8;
                    let mut inp = vec![0f32; nin];
                    let mut buf = vec![0f32; nbuf];
                    let mut out = vec![0f32; nout];
                    for v in inp.iter_mut() {
                        *v = if mode == 0 { lcg.bits() } else { lcg.audio() };
                    }
                    for v in buf.iter_mut() {
                        *v = lcg.bits();
                    }
                    for v in out.iter_mut() {
                        *v = lcg.bits();
                    }
                    let mut inp_s = inp.clone();
                    let mut buf_s = buf.clone();
                    let mut out_s = out.clone();
                    imdct36_blocks_scalar(&mut out_s, &mut buf_s, &mut inp_s, count, sw, bt);
                    let mut h = FNV_OFFSET;
                    h = hash_f32s(h, &out_s);
                    h = hash_f32s(h, &buf_s);
                    h = hash_f32s(h, &inp_s);
                    assert_eq!(h, golden[idx], "blocks count={count} sw={sw} bt={bt} mode={mode} idx={idx}");
                    // dispatched SIMD driver
                    let mut inp_v = inp.clone();
                    let mut buf_v = buf.clone();
                    let mut out_v = out.clone();
                    imdct36_blocks(&mut out_v, &mut buf_v, &mut inp_v, count, sw, bt);
                    assert_bits_eq(&out_v, &out_s, &format!("blocks simd out count={count} sw={sw} bt={bt} mode={mode}"));
                    assert_bits_eq(&buf_v, &buf_s, &format!("blocks simd buf count={count} sw={sw} bt={bt} mode={mode}"));
                    assert_bits_eq(&inp_v, &inp, &format!("blocks simd inp count={count} sw={sw} bt={bt} mode={mode}"));
                    idx += 1;
                }
            }
        }
    }
}

#[test]
fn oracle_four_block_group() {
    let ws = mdct_win_sse();
    let golden = parse_hashes(FOUR_HASHES);
    assert_eq!(golden.len(), 2 * 4 * 2 * 40);
    let mut lcg = lcg_after_blocks();
    let mut idx = 0usize;
    for sw in 0..2 {
        for bt in 0..4 {
            for mode in 0..2 {
                for _it in 0..40 {
                    let mut inp = [0f32; 80];
                    for v in inp.iter_mut() {
                        *v = if mode == 0 { lcg.bits() } else { lcg.audio() };
                    }
                    let mut buf = [0f32; 84];
                    for v in buf.iter_mut() {
                        *v = lcg.bits();
                    }
                    let mut out = [0f32; 588];
                    for v in out.iter_mut() {
                        *v = lcg.bits();
                    }
                    // scalar: 4 sequential imdct36 with the C driver's windows
                    let mut inp_s = inp;
                    let mut buf_s = buf;
                    let mut out_s = out;
                    four_imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &ws[sw][bt]);
                    let mut h = FNV_OFFSET;
                    h = hash_f32s(h, &out_s);
                    h = hash_f32s(h, &buf_s);
                    h = hash_f32s(h, &inp_s);
                    assert_eq!(h, golden[idx], "four sw={sw} bt={bt} mode={mode} idx={idx}");
                    // SIMD four-block kernels
                    #[cfg(target_arch = "x86_64")]
                    {
                        let mut o = out;
                        let mut b = buf;
                        rustmpeg_simd::imdct36::four_imdct36_sse(&mut o, &mut b, &inp, &ws[sw][bt]);
                        assert_bits_eq(&o, &out_s, &format!("four sse out sw={sw} bt={bt} mode={mode} idx={idx}"));
                        assert_bits_eq(&b, &buf_s, &format!("four sse buf sw={sw} bt={bt} mode={mode} idx={idx}"));
                        if std::is_x86_feature_detected!("avx") {
                            let mut o = out;
                            let mut b = buf;
                            rustmpeg_simd::imdct36::four_imdct36_avx(&mut o, &mut b, &inp, &ws[sw][bt]);
                            assert_bits_eq(&o, &out_s, &format!("four avx out sw={sw} bt={bt} mode={mode} idx={idx}"));
                            assert_bits_eq(&b, &buf_s, &format!("four avx buf sw={sw} bt={bt} mode={mode} idx={idx}"));
                        }
                    }
                    idx += 1;
                }
            }
        }
    }
}

#[test]
fn oracle_window_table_bits() {
    // Full 8x40 window table against the C oracle's mpadsp_init_tabs output.
    const WIN: [u32; 320] = [
        0x3ae8972c,         0x3bc11a10,         0x3c356532,         0x3c92a058,         0x3ce126e9,         0x3d2cddb3,
        0x3d8bbb5e,         0x3e0342c8,         0x3ed9f38d,         0xbeedda29,         0xbe2b1000,         0xbddb55cd,
        0xbda60948,         0xbd87e429,         0xbd68850a,         0xbd4c8e2a,         0xbd375820,         0xbd267997,
        0x00000000,         0x00000000,         0xbd188bd3,         0xbd0caf5b,         0xbd0250ed,         0xbcf2158c,
        0xbce126e9,         0xbcd16775,         0xbcc28072,         0xbcb42a9c,         0xbca62859,         0xbc984162,
        0xbc8a3f1f,         0xbc77d292,         0xbc5a048d,         0xbc3a85a3,         0xbc18a85e,         0xbbe71f84,
        0xbb942c17,         0xbad52144,         0x00000000,         0x00000000,         0x3ae8972c,         0x3bc11a10,
        0x3c356532,         0x3c92a058,         0x3ce126e9,         0x3d2cddb3,         0x3d8bbb5e,         0x3e0342c8,
        0x3ed9f38d,         0xbeedda29,         0xbe2b1000,         0xbddb55cd,         0xbda60948,         0xbd87e429,
        0xbd68850a,         0xbd4c8e2a,         0xbd375820,         0xbd267997,         0x00000000,         0x00000000,
        0xbd18b108,         0xbd0de621,         0xbd057aea,         0xbcfdd512,         0xbcf3b3e9,         0xbcec1414,
        0xbce4a547,         0xbcd1ceea,         0xbcb2cb96,         0xbc8931c6,         0xbc2dcf94,         0xbb70d06a,
        0x80000000,         0x80000000,         0x80000000,         0x80000000,         0x80000000,         0x80000000,
        0x00000000,         0x00000000,         0x3bc11a10,         0x3ce126e9,         0x3e0342c8,         0xbe2b1000,
        0xbd87e429,         0xbd375820,         0xbd0caf5b,         0xbce126e9,         0xbcb42a9c,         0xbc8a3f1f,
        0xbc3a85a3,         0xbb942c17,         0x00000000,         0x00000000,         0x00000000,         0x00000000,
        0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,
        0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,
        0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,
        0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,
        0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,         0x00000000,
        0x3c87c7c1,         0x3da5072f,         0x3ec4644e,         0xbefff15b,         0xbe4734dd,         0xbe00eb51,
        0xbdbb2fb0,         0xbd93166f,         0xbd73cdbc,         0xbd518597,         0xbd38ed22,         0xbd26a231,
        0x00000000,         0x00000000,         0xbd188bd3,         0xbd0caf5b,         0xbd0250ed,         0xbcf2158c,
        0xbce126e9,         0xbcd16775,         0xbcc28072,         0xbcb42a9c,         0xbca62859,         0xbc984162,
        0xbc8a3f1f,         0xbc77d292,         0xbc5a048d,         0xbc3a85a3,         0xbc18a85e,         0xbbe71f84,
        0xbb942c17,         0xbad52144,         0x00000000,         0x00000000,         0x3ae8972c,         0xbbc11a10,
        0x3c356532,         0xbc92a058,         0x3ce126e9,         0xbd2cddb3,         0x3d8bbb5e,         0xbe0342c8,
        0x3ed9f38d,         0x3eedda29,         0xbe2b1000,         0x3ddb55cd,         0xbda60948,         0x3d87e429,
        0xbd68850a,         0x3d4c8e2a,         0xbd375820,         0x3d267997,         0x00000000,         0x80000000,
        0xbd188bd3,         0x3d0caf5b,         0xbd0250ed,         0x3cf2158c,         0xbce126e9,         0x3cd16775,
        0xbcc28072,         0x3cb42a9c,         0xbca62859,         0x3c984162,         0xbc8a3f1f,         0x3c77d292,
        0xbc5a048d,         0x3c3a85a3,         0xbc18a85e,         0x3be71f84,         0xbb942c17,         0x3ad52144,
        0x00000000,         0x80000000,         0x3ae8972c,         0xbbc11a10,         0x3c356532,         0xbc92a058,
        0x3ce126e9,         0xbd2cddb3,         0x3d8bbb5e,         0xbe0342c8,         0x3ed9f38d,         0x3eedda29,
        0xbe2b1000,         0x3ddb55cd,         0xbda60948,         0x3d87e429,         0xbd68850a,         0x3d4c8e2a,
        0xbd375820,         0x3d267997,         0x00000000,         0x80000000,         0xbd18b108,         0x3d0de621,
        0xbd057aea,         0x3cfdd512,         0xbcf3b3e9,         0x3cec1414,         0xbce4a547,         0x3cd1ceea,
        0xbcb2cb96,         0x3c8931c6,         0xbc2dcf94,         0x3b70d06a,         0x80000000,         0x00000000,
        0x80000000,         0x00000000,         0x80000000,         0x00000000,         0x00000000,         0x80000000,
        0x3bc11a10,         0xbce126e9,         0x3e0342c8,         0x3e2b1000,         0xbd87e429,         0x3d375820,
        0xbd0caf5b,         0x3ce126e9,         0xbcb42a9c,         0x3c8a3f1f,         0xbc3a85a3,         0x3b942c17,
        0x00000000,         0x80000000,         0x00000000,         0x80000000,         0x00000000,         0x80000000,
        0x00000000,         0x80000000,         0x00000000,         0x80000000,         0x00000000,         0x80000000,
        0x00000000,         0x80000000,         0x00000000,         0x80000000,         0x00000000,         0x80000000,
        0x00000000,         0x80000000,         0x00000000,         0x80000000,         0x00000000,         0x80000000,
        0x00000000,         0x80000000,         0x00000000,         0x80000000,         0x00000000,         0x80000000,
        0x00000000,         0x80000000,         0x00000000,         0x80000000,         0x3c87c7c1,         0xbda5072f,
        0x3ec4644e,         0x3efff15b,         0xbe4734dd,         0x3e00eb51,         0xbdbb2fb0,         0x3d93166f,
        0xbd73cdbc,         0x3d518597,         0xbd38ed22,         0x3d26a231,         0x00000000,         0x80000000,
        0xbd188bd3,         0x3d0caf5b,         0xbd0250ed,         0x3cf2158c,         0xbce126e9,         0x3cd16775,
        0xbcc28072,         0x3cb42a9c,         0xbca62859,         0x3c984162,         0xbc8a3f1f,         0x3c77d292,
        0xbc5a048d,         0x3c3a85a3,         0xbc18a85e,         0x3be71f84,         0xbb942c17,         0x3ad52144,
        0x00000000,         0x80000000,
    ];
    let w = mdct_win_float();
    let mut flat = [0u32; 320];
    for j in 0..8 {
        for i in 0..40 {
            flat[j * 40 + i] = w[j][i].to_bits();
        }
    }
    assert_eq!(flat, WIN, "mdct_win_float differs from the C oracle");
    // mdct_win_sse interleaving (ff_mpadsp_init_x86_tabs)
    let t = mdct_win_sse();
    for j in 0..4 {
        for i in 0..40 {
            assert_eq!(t[0][j][4 * i].to_bits(), w[j][i].to_bits());
            assert_eq!(t[0][j][4 * i + 1].to_bits(), w[j + 4][i].to_bits());
            assert_eq!(t[0][j][4 * i + 2].to_bits(), w[j][i].to_bits());
            assert_eq!(t[0][j][4 * i + 3].to_bits(), w[j + 4][i].to_bits());
            assert_eq!(t[1][j][4 * i].to_bits(), w[0][i].to_bits());
            assert_eq!(t[1][j][4 * i + 1].to_bits(), w[4][i].to_bits());
            assert_eq!(t[1][j][4 * i + 2].to_bits(), w[j][i].to_bits());
            assert_eq!(t[1][j][4 * i + 3].to_bits(), w[j + 4][i].to_bits());
        }
    }
}
