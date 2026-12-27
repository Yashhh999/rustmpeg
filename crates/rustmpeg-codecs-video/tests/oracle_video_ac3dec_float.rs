//! Oracle differential for the AC-3 / E-AC-3 floating-point decoder
//! (`libavcodec/ac3dec_float.c`, FFmpeg release/9.1).
//!
//! Real AC-3 / E-AC-3 frames (embedded as hex) produced by the system
//! ffmpeg 9.1 encoder are decoded with our decoder and with the system
//! ffmpeg 9.1 decoder. The oracle is run with `-cpuflags 0`, which forces
//! the pure-C reference codelets â€” the same scalar path this port targets
//! (the `rustmpeg-util` tx framework is itself verified bit-exact against a
//! pure-C release/9.1 build). The planar f32 samples must therefore match
//! **bit-exactly** (compared via `to_bits()`).
//!
//! Fixtures: first frame of a 440 Hz sine, 48 kHz stereo / 5.1, 44.1 kHz
//! mono, AC-3 and E-AC-3, encoded with `-b:a 192k` (448k for 5.1, 96k mono).
//! Frame sizes: 768 / 1792 / 416 / 768 / 1792 bytes.

use rustmpeg_codecs_video::ac3dec_float::{
    ff_ac3_find_syncword, ff_ac3_parse_header, kbd_window_init, AC3HeaderInfo, Ac3Decoder,
    Eac3Decoder,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AC3;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::AVPacket;
use std::process::Command;

const AC3_STEREO_HEX: &str = "0b77fe95144043e106f46370c0c0c21818187ff7aefdf3e7cf9f38ef70dfbe86f9f437cf871df3e7b7cf9f3e7cf9f197f7420409004a7feea9e87e1e3f595d58fa2641fd50faa1174c4a8f323cef22e23639b0e519322a9c4575d80732c69ed0553f25b7978ffafa3c46195c369535d4bd12d62a914dab0343bab0f2736b2f3f452cac3615d25a6f796e1fa33937d337bd044ca8ded84a892cddfcf87ab9e3a61b58eaad144eecb5134bf1ba0f44f1bd0c40f6c212f3c460cdfcca0ad3d4c08c7ed208bbe5104bbf52fea8056fea4159fc4e08b9fd4a07bafa4506bcf94307bdf6400bc2ecf8647f5f1e3e9d1e5e9b1e6e9a1e5e19228e592294a7feea9e87e1e3f595d58fa2641fd50faa1174c4a8f323cef0000000000000000000000000000000000000000000001b6cc0acd3af39f3e7509cbf730e6c4414df26496e9518a921b5b899cd194ff3e43b0a5fbd850abb9a35dfd1acfab52aef9f3a7baa0efa8890aa4ce9341ad09f674b4a914653fcf9f1f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7c0054231c275683c82a5d7e4406644c2f5b241c372a745ca5982f90c6c8f2ba27793919692d4979392bb54970bca4c9cd6aa2b0d3a5bc54231c275683c82a5d7e4406644c2f5b01800052ee3fea1079706844c675bc6e2f66c86d7259a8fa0d28c659a4242a94dad0f86d0968510612f51c92b72864291b818a0bd4d6bcb6d2ee3fea1079706844c675bc6e2f66c86930000521b38283fee082b9611b00690812e98df084d25c932a0494352c07238c9d16934c75651962af1270ddd7d61b54672a8da2487964e521b38283fee082b9611b00690812e98d260001f991ecfbe14343fb6cbdc9ff4e1cfba9908822b5daebcb5e8870a76e9a59b7f66b88cad55864255123c2ece79d08215c7014c0ecadf991ecfbe14343fb6cbdc9ff4e1cfba980c0002c7ea3b686fae535c1a506be7524d526bd169358f9bcb20b2cbd0a5d4a216f570e8610469da6916599d0addaee2c0fa349541f10cb6c7ea3b686fae535c1a506be7524d526b90000283f";
const AC3_51_HEX: &str = "0b77b50b1e40ebf8403eff99ff0841fc3f87f0dd5c3e86fbfe757cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf871deabd786f9fbe7cfa1be7cf9f1ff3abe7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7c7fceaf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f1ff3abe7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7c7fceb97f8020408102040900000001df35ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b6b02aaad2b7cef7bd82558cfcc2fbaa6c35f865f0d041e0d2b76e6775398a86416e25b3eb623c355b93ca21fa8a643dda2e3bb2d944cc426b4f1cd813168f3545fe4c2ea2f64b43c2c2f2b5342faa5354d9b26a8f776def3f1f0c7633351b6d06642c8c5b6451d23eae378d601da9d38eda219a90ba3ddc158827ad604261f3e122c1c373912b1b34fa93914affad4210adbc7510d2abd75d0926fdb6707923f7adc05517fc2fa06506f9af503502fd6fcfc3b40112fcb981521fa3702d36fb3402739f7308233ef5af02943f22d83d51f22b8455ff6b0557eea45daee9c55bee944daea905deec8c660000001dad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe7cd6b5a000003b5ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b40000077cd6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe78d6b5a000003b01f01880a6ca95d19278fe447f09d3e7cfa1b57b5dd6a7b0df3ddefd2d2a5596eb7e89cc342fc6c2acf6bce74f9f39d8e61a67359f3f4961c5c6afdc80000001df35ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7d0dad6b47718d386f4174bc3bea910c120ac4103100760cade1db9e1a12587158b51b6499111c924ac1686e63896bb687ff4ed411d14b317c3b2e5bd3ce3b3ba9456b8a6b20951d75a2519b4db3032ad2000003b5ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b40000077cd6b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df3e6b5ad000001dad7cf9f36db6db6dbc78f1e3c6edb6db6db6db7cf9ad6b4000007603e030014e95c20000000ef9ad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe6ed6b5b00fb0c307d1b5c779c24915d7990b5c633e899811ac426ebd98a72ba092b246db1268fa0c56b9c546dc8f7764689161b646e74dabc35918eb22acdd78d99bd6927133a65481dc5225a5d38993000001dad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe7cd6b5a000003be6b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9f35ad6800000ed6be7cf9b6db6db6de3c78f1e376db6db6db6dbe7cd6b5a000003b01f01800a74562000000077cd6b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df3f6b5ad73ec9e871d7cd2d3da432081290b6906221484b6c0b86d6d6d2fce24f21d50ad0e4b3c249942212a8172ee1f24eb3649393f1c420a348914ac7174049c5e6b3686d0aa644c6138a4e525a9d6a800000ed6b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df3e6b5ad000001df35ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b40000076b5f3e7cdb6db6db6f1e3c78f1bb6db6db6db6df3e6b5ad000001d80f80c0053a56f80000003be6b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6fa2b5ad6fdab2af7d162f907e62512dff83551f9e1011b92d6b228d7d1ae112c7a065699722d4e09aed1826425507629b412db649aef6d4d112f784ae84a5c01464ef2f61d9470922e4af6353760b76b6c0000076b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9f35ad6800000ef9ad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe7cd6b5a000003b5af9f3e6db6db6db78f1e3c78ddb6db6db6db6f9f35ad6800000ec07c060026c2e7c0000001df35ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7ce5ad6b645f099e534f18ff1834e373ba333fc249fd4b28cea968dbd5679d34b61721493d166ab9c66a8bd49430bfab37fae5cf9ae5e41b615d38c13b1309511abd5a961dbc60d9544d65c365867890a6000003b5ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b40000077cd6b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df3e6b5ad000001dad7cf9f36db6db6dbc78f1e3c6edb6db6db6db7cf9ad6b4000007600000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000cc96";
const AC3_MONO_HEX: &str = "0b7778624c402f842be1877b875dfbe7d5df3e7ef9f3e7cfa1577cf8cbfb2103013d7af6507c046b10321857ebefb745007a7adfb20dc37bb0f583c21347954b5961ad465416b32090c585526c9da374a5fdb8c416ac69e345ad1ad2a9f6dc228b8704e3ccd20bb5d7389b0dd4882be35c727e96c5a3eb78521ef8087b98c773a9466fb9c567ca035fda8357dac257fb424feb414ffb81481c00400c00f0c7ee0cbee0cbed0cfcd0cfcc0d3cc153cb157cb157cb157aa1dbca1dbaa1da05556054a3c5811d8be7153714d1d8f9ebfa546b577cad06ad6f6b577e9613ea4a9cd74e921c27d4ab51d6ea1a97b5e13ea4a96d84c95f4274b6bc27ca6dbe7cad2d1b71d2be7cfd45784a9f0124e7b32b8697328e11ebaf060ba376e1ca8105162c295251548ca4803c81f393bf82b944247cbf12bd86de0dbb1ac6e5a5836bc1cd6b24a011409f1dd7d1b1da0db0cdc6f0a2b7695ac05dada36e173725626528032f97b1601db316d744d32b97de6ddd00b48d5160bb32c4d9a74b4a016d27b6dd74e96dbb428851a606a376353a4e1ad8332bb8e1c9b91200000000000000000b9b";
const EAC3_STEREO_HEX: &str = "0b77017f3487c0002084210838008c06060601818187bd77ef9f3e7cf9c77b86fdf437cfa1be7c38ef9f3dbe7cf9f3e7cf80094ffdd53d0fc3c7eb2bab1f44c83faa1f5422e98951e643e7791711b1cd8728c99154e21dd7b0172f62e7b20b53b92ade2f0ffd7d1e230cae1b4a9aea5e896b1548a6d581a1dd3c3a4f36d95cfa8a2c95fd82ba25936de6dd1f918e4afb333db41132a37b612a2466df9f1e5ce3a61b58eaad149fb5a1497c5d0e8bcde0c83de115ef230dbf650ad3d4c08c7ed208bbe5104bbf52fea8056fea4159fc4e08b9fd4a07bafa4506bcf94307bdf6400bc2ecf8647f3c72eb893eb873eb473e3494eb0954a7feea9e87e1e3f595d58fa2641fd50faa1174c4a8f321f3bc0000000000000000000000000000000000000000000000006edb6a4134ebce7cf9d4272fdcc39b110537c9925ba5462a486d6e26734653fcf90ec297ef6142aee68d77f46b3ead4abbe7ce9eea83bea2242a933a4d06b427d9d2d2a45194ff3e7c7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f00a846384ead079054bafc880cc89a2f5ba1cdcdb0eb0691b8e52c9886245d40ab540760da3c95c95d22d595ab456d5133712d7493178a846384ead079054bafc880cc89a2f5b7000a5dc7fd420f2e0d0898ceb78dc5ea6c87ad6b4e1ed60af282946362b084255348acb4f290e6128e5023cde9038cc5530283a6a3562da5dc7fd420f2e0d0898ceb78dc5ea6c86e900a43670507fdc10572c23600d21022e98e5ae2b6b526b79291502a94818070ec828e7573f1b62893a589685d5b5a8d888a933864cd9ca43670507fdc10572c23600d21022e98dd203f323d9f7c28687f6d97b93fe9c39fba9e8daa4ebb6720bd75e5a5ed18a7c26c139ec7b82cd872a8c74a50be71dc64101696caa67b5bf323d9f7c28687f6d97b93fe9c39fba9b80058fd476d0df5ca6b834a0d7cea497526ba9de72cd7808558e590531db8a5d294a3b1ea1eb25a4b2cf91aacc0acb1b68a2bb2c8b48a6d8fd476d0df5ca6b834a0d7cea497526b7900000000000082dc";
const EAC3_51_HEX: &str = "0b77037f3f87c00020f820000200400004001fcc7e0107e1f87e10fa1beff9d5f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e1c77aaf5e1be7ef9f3e86f9f3e7c7fceaf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f1ff3abe7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7c7fceaf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f3e7cf9f1ff3a80000001df35ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b6b02aaad2b7cef7bd82558cfcc2fbaa6c35f865f0d041e234addb99dd4e62a19046e246cf93622f0b55b93ca21f6a2764357672e34eca594133284cb4b8e560262e8f3a9f7f8984e9f7b12ce782c2d9594ce5f2a51aa566c4d48f3bb57bc7ddf063a8ca6a1b668198e590c59b2147447cae1bc55803b49d1c7568833521747bb82b104f5ac084c3e7c2458386e722563669f5272295ff5a84215b78ea21a557aeba124dfb6ce0f247ef5b80aa2ff85f40ca0df35ea06a05fadf9f87680225f97302a43f46e05a6df66804e73ee610467deb5e05287e45b07aa3e45708abfed60aafdd48bb5dd38ab7dd289b5d520bbdd918cc0000003b5ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b40000076b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9f35ad6800000ef9ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf1ad6b4000007600a6ca95d19278fe447f09d3e7cfa1b57b5dd6a7b0df3ddefd2d2a5596eb7e89cc342fc6c2acf6bce74f9f39d8e61a67359f3f4961c5c6afdc8000000ef9ad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe70d6b583b7b1a70de82e97877d52218241588880c3039779a484a6732ea6ca38b5f95230c2c6be5ada530773a474851900cc8cbbb6368a5c4ce9d98ffe8660e5fec9b4bb338ba0952027011605fa328df9318a6e31228fed9e882a3376c84cab6a40000076b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9f35ad6800000ed6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe7cd6b5a000003be6b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9e35ad6800000e9014e95c200000077cd6b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df486b5ae807361860fa36b8ef384922baf32162e28c7c1a6216d6d6845908ab83d18c225c79f0c3e2ca6e44c38774aaeb658d99d6bbe28c6ee4dddd88d123230a5056e0d86568bd667d83a847419ca986300bd921fb75a62c7d06ab8a46944e26ca6000003b5ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b40000076b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df3e6b5ad000001df35ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf1ad6b4000007480a745620000003be6b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9d35ad6b9f393d0e3af9a5a7b48641025216d28308420e34d50a933830322a75dd73d887d909206e0774ba8936c02481f16b91d25a08c17cb9b867849d635191846f67ba48104c1f43373d81a68fcb97e53e7f0d8eab73dad298aa7149497a75b55000001dad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe7cd6b5a000003b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9f35ad6800000ef9ad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe78d6b5a000003a4053a56f8000001df35ad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b3ed4655efa2c5f20fcc4a25bff06aa2fcb85ff2eed88a26d29130b1bb6f8325d7492a703f59c9bd0cec9e9bd0c5a4b5cb8992eaaaa8584a96825e7cc89cb76b7ee81e505a3c99c3c9f77803e410920ab17cd79f5d717289ec69d81ddae0d800000ed6b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df3e6b5ad000001dad7cf9f36db6db6dbc78f1e3c78db6db6db6db7cf9ad6b40000077cd6b5f3e7cdb6db6db6f1e3c78f1e36db6db6db6df3c6b5ad000001d2026c2e7c000000ef9ad6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe82d6b5b22f6133ca69e31fe3069c6e774667de1325fa54a00e8cbd75968b78b76fa29c066d5a768063cd02556af11a523cbb865c69e8892586eaa86ff5ec6ad6472d20b0c81e30d98aa1ed7d4290f5e6f0d547f64ae8feef73372cb8761a624364c0000076b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9f35ad6800000ed6be7cf9b6db6db6de3c78f1e3c6db6db6db6dbe7cd6b5a000003be6b5af9f3e6db6db6db78f1e3c78f1b6db6db6db6f9e35ad6800000e90000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000002fea";

fn hexdec(s: &str) -> Vec<u8> {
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

/// Walk `PATH` for `ffmpeg`, skipping any binary whose `-version` mentions
/// "rustmpeg" (the project's own CLI). Honors the `FFMPEG` override.
fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        let in_target = c.components().any(|x| x.as_os_str() == "target");
        if in_target || !c.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&c).arg("-version").output() {
            let v = String::from_utf8_lossy(&out.stdout).to_lowercase();
            if v.contains("rustmpeg") {
                continue;
            }
            return Some(c.into_os_string());
        }
    }
    None
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(
        out.status.success(),
        "{what}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Decode one frame with a generic `Decoder`; returns the planar f32 channels.
fn decode_with<D: Decoder>(mut dec: D, frame: &[u8]) -> Vec<Vec<f32>> {
    let mut par = AVCodecParameters::new(1, dec.codec_id());
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(frame))).unwrap();
    let f = loop {
        match dec.receive_frame() {
            Ok(f) => break f,
            Err(e) if e == AVERROR_EAGAIN => panic!("no frame produced"),
            Err(e) => panic!("decode error {e}"),
        }
    };
    let nch = f.ch_layout.nb_channels.max(0) as usize;
    let mut out = vec![Vec::new(); nch];
    for c in 0..nch {
        let plane = f.plane(c);
        for ch in plane.chunks_exact(4) {
            out[c].push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
    }
    out
}

/// Decode one frame with our decoder; returns the planar f32 channels.
fn decode_ours(frame: &[u8], eac3: bool) -> Vec<Vec<f32>> {
    if eac3 {
        decode_with(Eac3Decoder::new(), frame)
    } else {
        decode_with(Ac3Decoder::new(), frame)
    }
}

/// Decode one frame with the system ffmpeg 9.1 (`-cpuflags 0`), deinterleaved.
fn decode_ref(ffmpeg: &std::ffi::OsStr, frame: &[u8], demuxer: &str, channels: usize) -> Vec<Vec<f32>> {
    // Unique dir per call: tests run on parallel threads and would otherwise
    // clobber each other's in./ref.f32 files.
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_ac3dec_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let in_path = dir.join(format!("in.{demuxer}"));
    let out_path = dir.join("ref.f32");
    std::fs::write(&in_path, frame).unwrap();
    run_ok(
        Command::new(ffmpeg)
            .args(["-y", "-hide_banner", "-loglevel", "error", "-cpuflags", "0"])
            .args(["-f", demuxer, "-i"])
            .arg(&in_path)
            .args(["-f", "f32le", "-acodec", "pcm_f32le"])
            .arg(&out_path),
        "oracle decode",
    );
    let raw = std::fs::read(&out_path).unwrap();
    let interleaved: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut out = vec![Vec::new(); channels];
    for (i, v) in interleaved.iter().enumerate() {
        out[i % channels].push(*v);
    }
    let _ = std::fs::remove_dir_all(&dir);
    out
}

fn check(name: &str, hex: &str, demuxer: &str, channels: usize, eac3: bool) {
    let frame = hexdec(hex);
    let ours = decode_ours(&frame, eac3);
    assert_eq!(ours.len(), channels, "{name}: our channel count");
    let Some(ff) = system_ffmpeg() else {
        eprintln!("{name}: system ffmpeg not found on PATH; skipping oracle compare");
        return;
    };
    let reference = decode_ref(&ff, &frame, demuxer, channels);
    assert_eq!(reference.len(), channels, "{name}: oracle channel count");
    for ch in 0..channels {
        assert_eq!(
            ours[ch].len(),
            reference[ch].len(),
            "{name} ch{ch}: sample count ours={} ref={}",
            ours[ch].len(),
            reference[ch].len()
        );
        for i in 0..ours[ch].len() {
            assert_eq!(
                ours[ch][i].to_bits(),
                reference[ch][i].to_bits(),
                "{name} ch{ch} sample {i}: ours={:?} ref={:?}",
                ours[ch][i],
                reference[ch][i]
            );
        }
    }
}

#[test]
fn ac3_stereo_48k() {
    check("ac3_stereo", AC3_STEREO_HEX, "ac3", 2, false);
}

#[test]
fn ac3_51_48k() {
    check("ac3_51", AC3_51_HEX, "ac3", 6, false);
}

#[test]
fn ac3_mono_441() {
    check("ac3_mono", AC3_MONO_HEX, "ac3", 1, false);
}

#[test]
fn eac3_stereo_48k() {
    check("eac3_stereo", EAC3_STEREO_HEX, "eac3", 2, true);
}

#[test]
fn eac3_51_48k() {
    check("eac3_51", EAC3_51_HEX, "eac3", 6, true);
}

#[test]
fn syncword_and_header() {
    // syncword finder
    let mut buf = [0u8; 64];
    buf[8] = 0x0B;
    buf[9] = 0x77;
    assert_eq!(ff_ac3_find_syncword(&buf, 64), 8);
    // header fields of the embedded AC-3 stereo frame
    let frame = hexdec(AC3_STEREO_HEX);
    let mut gbc = rustmpeg_bitstream::reader::GetBitContext::init_get_bits(&frame);
    let mut hdr = AC3HeaderInfo::default();
    assert_eq!(ff_ac3_parse_header(&mut gbc, &mut hdr), 0);
    assert_eq!(hdr.sync_word, 0x0B77);
    assert_eq!(hdr.bitstream_id, 8);
    assert_eq!(hdr.channel_mode, 2);
    assert_eq!(hdr.lfe_on, 0);
    assert_eq!(hdr.sample_rate, 48000);
    assert_eq!(hdr.channels, 2);
    assert_eq!(hdr.num_blocks, 6);
    assert_eq!(hdr.frame_size, 768);
    // E-AC-3 header
    let eframe = hexdec(EAC3_STEREO_HEX);
    let mut gbc = rustmpeg_bitstream::reader::GetBitContext::init_get_bits(&eframe);
    let mut hdr = AC3HeaderInfo::default();
    assert_eq!(ff_ac3_parse_header(&mut gbc, &mut hdr), 0);
    assert!(hdr.bitstream_id > 10);
    assert_eq!(hdr.frame_type, 0); // independent
    assert_eq!(hdr.num_blocks, 6);
    assert_eq!(hdr.sample_rate, 48000);
}

#[test]
fn kbd_window_monotonic() {
    let mut w = [0f32; 256];
    kbd_window_init(&mut w, 5.0, 256);
    // KBD window starts at sqrt(scale) > 0, is ~sqrt(0.5) at the midpoint and
    // rises monotonically to 1 at the last sample.
    assert!(w[0] > 0.0 && w[0] < 0.5, "w[0]={}", w[0]);
    for i in 1..256 {
        assert!(w[i] >= w[i - 1], "non-monotonic at {i}");
    }
    assert!(w[128] > 0.5 && w[128] < 0.9, "w[128]={}", w[128]);
    assert!(w[255] > 0.99 && w[255] <= 1.0, "w[255]={}", w[255]);
}

#[test]
fn decoder_trait_flush() {
    // The Decoder trait path + flush must not panic and must report EOF after
    // flush.
    let frame = hexdec(AC3_STEREO_HEX);
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_AC3);
    let mut dec = Ac3Decoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&frame))).unwrap();
    let _ = dec.receive_frame().unwrap();
    dec.flush();
    dec.send_packet(None).unwrap();
    assert!(matches!(dec.receive_frame(), Err(rustmpeg_util::AVERROR_EOF)));
}
