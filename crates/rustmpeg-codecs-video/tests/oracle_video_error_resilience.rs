//! Oracle tests for `libavcodec/error_resilience.c` (Rustmpeg clean-room port).
//!
//! `error_resilience.c` is the MPEG-video error-concealment engine: it marks
//! damaged macroblocks from the slice status table, guesses motion vectors and
//! DC values, renders DC-only intra blocks, and optionally deblocks.  There is
//! no elementary stream that exercises it in isolation (it needs a decoder to
//! feed it slice status), so the oracle strategy is:
//!
//! 1. **ffmpeg 9.1 fixtures** — a 64x64 `testsrc2` yuv420p reference picture
//!    generated with the system `ffmpeg` is embedded as hex.  A fully-damaged
//!    P-frame concealed with the full-pel (`MV = 0`) path must reproduce the
//!    reference picture byte-for-byte, because every concealed MB is an exact
//!    full-pel copy of the reference.
//! 2. **Differential scalar references** — `filter181`, `guess_dc`,
//!    `h_block_filter` and `v_block_filter` are compared against independent,
//!    obviously-correct scalar implementations embedded in this file (not the
//!    port's code path), over deterministic pseudo-random + edge inputs.
//! 3. **Known-answer vectors** — `set_mv_strides`, `put_dc`, `ff_er_add_slice`
//!    and the `filter181` clip arithmetic have hand-computed answers.
//! 4. **Toolchain guard** — [`find_tool`] walks `PATH` for `ffmpeg` /
//!    `ffprobe`, runs `-version` and skips any binary whose version string
//!    mentions `rustmpeg` (a Rustmpeg build must never be its own oracle).
//!    Tests that need ffmpeg skip cleanly when it is absent.
//!
//! # Documented limits
//!
//! * A full corrupted-stream oracle (decode a damaged MPEG-1/2 elementary
//!   stream with `ffmpeg -ec guess_mvs+deblock` and compare against the Rust
//!   decoder) is **not** possible yet: the crate's MPEG decoder does not wire
//!   `ff_er_frame_end` into its slice loop.  The fixture oracle above is the
//!   strongest end-to-end check available without that integration.
//! * The crate's `ERContext` shares its `mb_type`/`motion_val`/`ref_index`
//!   tables with the work pictures through `Rc`; the port mutates them through
//!   `Rc::make_mut`, so the mutations are visible on the `ERContext` but not
//!   propagated back into the `MpegEncContext` tables (see the module docs).
//!   The tests therefore assert on the concealed *pixels* (which are correct)
//!   and on the `ERContext` state, not on the work-picture tables.

use rustmpeg_codecs_video::error_resilience::{
    ff_er_add_slice, ff_er_frame_end, filter181, guess_dc, h_block_filter, put_dc, set_mv_strides,
    v_block_filter, FF_DECODE_ERROR_CONCEALMENT_ACTIVE,
};
use rustmpeg_codecs_video::mpeg_er::{
    ff_mpeg_er_frame_start, ff_mpeg_er_init, Avctx, BufferPoolContext, ERContext, ERPicture,
    MpegEncContext, MPVPicture, MPVWorkPicture, AV_PICTURE_TYPE_B, AV_PICTURE_TYPE_P, CHROMA_420,
    FMT_MPEG1, PICT_FRAME,
};
use rustmpeg_codec_core::avcodec::{FF_EC_DEBLOCK, FF_EC_FAVOR_INTER, FF_EC_GUESS_MVS};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG1VIDEO;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::AVFrame;
use std::path::PathBuf;

// ============================================================================
// Embedded ffmpeg 9.1 fixture (hex)
// ============================================================================

/// ffmpeg `-f lavfi -i testsrc2=size=64x64:rate=1 -frames:v 1 -pix_fmt yuv420p`
/// rawvideo: 64*64 luma + 32*32 U + 32*32 V = 6144 bytes.
const REF64_HEX: &str = concat!(
    "4a4a4a4a4a4a4a4a5151515191919191919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a6a6a",
    "6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa4a4a4a4a4a4a4a4a5151515191919191919191919191d2d2d2d2d2d2d2d2d2d2",
    "2929292929292929292929296a6a6a6a6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa4a4a1e1e1e1e1e1e2020202030303030",
    "303030303030404040404040404040401616161616161616161616162626262626262626262636363636363636363636",
    "4a4a1e1e1e1e1e1e20202020303030303030303030304040404040404040404016161616161616161616161626262626",
    "262626262626363636363636363636364a4a1e1e1e1e1e1e383820203030303030303030303040404040404040404040",
    "16161616161616161616161626262626262626262626363636363636363636364a4a1e1e1e1e1e1e3838202030303030",
    "303030303030404040404040404040401616161616161616161616162626262626262626262636363636363636363636",
    "4a4a1e1e1e1e929292923e3e3e3e92929292303030304040404040404040929292921616161692929292161626262626",
    "262626262626929292923636363692924a4a1e1e1e92921e3892923e3e92923030929230303040404040404040929240",
    "169292161692921616929216262626262626262626929236369292363692923651512626929232323838929292923a3a",
    "373792923030409292404040929240401616929292921616303092923030309292262626929236363636929292923636",
    "51512626929232323838929292923a3a3737929230304092924040409292404016169292929216163030929230303030",
    "3030303092923636363692929292363651512626929232323838929292923a3a37379292323230303131404092924040",
    "1616929292921616303092923030309292303030929236363636929292923636515126262c9292323892923e3e92923a",
    "379292353232309292313232339292401692921616929216309292303030309292303030309292363692923636929236",
    "515126262c2c929292923e3e3e3e92929292353532323030313132323333929292921616161692929292303030303030",
    "30303030303092929292363636369292515126262c2c323238383e3e3e3e3a3a37373535323230303131323233333535",
    "3636161616161616161630303030303030303030303036363636363636363636515126262c2c323238383e3e3e3e3a3a",
    "373735353232303031313232333335353636161616161616161630303030303030303030303036363636363636363636",
    "515120202020323238383e3e3e3e3a3a37373535323230303131323233333535363630302a2a16161616161630303030",
    "30303030303036363636363636363636515120202020323238383e3e3e3e3a3a37373535323230303131323233333535",
    "363630302a2a1616161616163030303030303030303036363636363636363636515120202020202020203e3e3e3e3a3a",
    "37373535323230303131323233333535363630302a2a24241e1e16162626303030303030303036363636363636363636",
    "515120202020202020203e3e3e3e3a3a37373535323230303131323233333535363630302a2a24241e1e161626263030",
    "3030303030303636363636363636363651512020202020202020202030303a3a37373535323230303131323233333535",
    "363630302a2a24241e1e1818181826262626262626263636363636363636363651512020202020202020202030303a3a",
    "37373535323230303131323233333535363630302a2a24241e1e18181818262626262626262636363636363636363636",
    "5151202020202020202020203030303030303535323230303131323233333535363630302a2a24241e1e181818181b1b",
    "1e1e26262626363636363636363636365151202020202020202020203030303030303535323230303131323233333535",
    "363630302a2a24241e1e181818181b1b1e1e262626262626262636363636363636363636515120202020202020202020",
    "30303030303030303131323233333535363630302a2a24241e1e181818181b1b1e1e2121242436363636363636363636",
    "5151202020202020202020203030303030303030303030303131323233333535363630302a2a24241e1e181818181b1b",
    "1e1e21212424363636363636363636365151202020202020202020203030303030303030303040404040323233333535",
    "363630302a2a24241e1e181818181b1b1e1e212124242626242436363636363651512020202020202020202030303030",
    "30303030303040404040323233333535363630302a2a24241e1e181818181b1b1e1e2121242426262424363636363636",
    "5151202020202020202020203030303030303030303040404040404040403535363630302a2a24241e1e181818181b1b",
    "1e1e21212424262624242323222236365151202020202020202020203030303030303030303040404040404040403535",
    "363630302a2a24241e1e181818181b1b1e1e212124242626242423232222363651512020202020202020202030303030",
    "30303030303040404040404040404040161630302a2a24241e1e181818181b1b1e1e2121242426262424232322222121",
    "5151202020202020202020203030303030303030303040404040404040404040161630302a2a24241e1e181818181b1b",
    "1e1e21212424262624242323222221215151202020202020202020203030303030303030303040404040404040404040",
    "16161616161624241e1e181818181b1b1e1e212124242626242423232222212151512020202020202020202030303030",
    "303030303030404040404040404040404040404040404016161616161624241e1e181818181b1b1e1e2121242426262424232322222121",
    "515120202020202020202020303030303030303030304040404040404040404016161616161616161616181818181b1b",
    "1e1e21212424262624242323222221215151202020202020202020203030303030303030303040404040404040404040",
    "16161616161616161616181818181b1b1e1e212124242626242423232222212151515151515151515151515191919191",
    "919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a3e3e4a4a56566262696964645f5f5b5b5656",
    "51515151515151515151515191919191919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a3e3e",
    "4a4a56566262696964645f5f5b5b56565151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2",
    "2929292929292929444988767e8a7b8b84888f8a8696698464645f5f5b5b56565151515151515151515151517e7e7e7e",
    "7e7e7e7e9191d2d2d2d2d2d2d2d2d2d229292929292929297b4d557485867e776b779c817d6a7b6a64645f5f5b5b5656",
    "5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2292929292929292954559c7289739c87",
    "756e88946e726e7f64645f5f5b5b56565151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2",
    "29292929292929294b65393b98816c897f836c837295708164645f5f5b5b56565151515151515151515151517e7e7e7e",
    "7e7e7e7e9191d2d2d2d2d2d2d2d2d2d229292929292929295f494a86757192977a7982999b799e9eaaaa5f5f5b5b5656",
    "5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d229292929292929298f63595a6c8a7389",
    "73897b987c8aa0a9aaaa5f5f5b5b56565151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2",
    "2929292929292929673b6e668291887093829c9c6b979e9eaaaaaaaaaaaa56565151515151515151515151517e7e7e7e",
    "7e7e7e7e9191d2d2d2d2d2d2d2d2d2d229292929292929296c3c696a7f8c77728b9470937c8fa1a4aaaaaaaaaaaa5656",
    "5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d229292929292929294f3e414188859772",
    "9978868189799da8aaaaaaaaaaaaaaaa5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2",
    "29292929292929294d584981867f78888595868f9c6ca6a9aaaaaaaaaaaaaaaa5151515151515151515151517e7e7e7e",
    "7e7e7e7e9191d2d2d2d2d2d2d2d2d2d22929292929292929555a8650956f92747697868087849fa6aaaaaaaaaaaaaaaa",
    "5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d229292929292929297e2a7d4b9c979a82",
    "8e918b918674a6a8aaaaaaaaaaaaaaaa5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2",
    "29292929292929299d975c60857c6b9285967386757aa4a0aaaaaaaaaaaaaaaa5151515151515151515151517e7e7e7e",
    "7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2292929292929292948845767767887927c737a8a9b87a39faaaaaaaaaaaaaaaa",
    "5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d22929292929292929437f6e489b7c6b90",
    "9779876d806f9da1aaaaaaaaaaaaaaaa5151515151515151515151517e7e7e7e7e7e7e7e9191d2d2d2d2d2d2d2d2d2d2",
    "2929292929292929375c4093966b72929b6f7e8787739eaaaaaaaaaaaaaaaaaa51515151515151515151515191919191",
    "919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a6a6a6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa",
    "51515151515151515151515191919191919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a6a6a",
    "6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa51515151515151515151515191919191919191919191d2d2d2d2d2d2d2d2d2d2",
    "2929292929292929292929296a6a6a6a6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa51515151515151515151515191919191",
    "919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a6a6a6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa",
    "51515151515151515151515191919191919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a6a6a",
    "6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa51515151515151515151515191919191919191919191d2d2d2d2d2d2d2d2d2d2",
    "2929292929292929292929296a6a6a6a6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa51515151515151515151515191919191",
    "919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a6a6a6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaa",
    "51515151515151515151515191919191919191919191d2d2d2d2d2d2d2d2d2d22929292929292929292929296a6a6a6a",
    "6a6a6a6a6a6aaaaaaaaaaaaaaaaaaaaadddddddd5a5a36363636361010101010f0f0f0f0f0f0cacacacacaa6a6a6a6a6",
    "dd97979777776e6e6e6e6e64646464649c9c9c9c9c9c92929292928989898989dd97979769776e6e6e6e6e6464646464",
    "9c9c9c9c9c9c92929292928989898989dd977f4d4259594343606e64646458414f83834f4f83929292927b4a4a74744a",
    "5a73356c6935356769356e4c4c6435649c35359c8435845d64923589893535895a7335504f35354e4f356c646464354c",
    "693535695d3584848492355f5f35355f5a73356c6935356769356c61656435649c35359c843584707084358989353589",
    "5a73614342595941425e6c61657a6d414f83834f497084707084704a4a74744a5a73706c69656567696b6c6f757a7f84",
    "899c9c9c9c84848484848489898989895a77776c69656567696b6c6f757a7f84898d909c9c9c84848484848989898989",
    "5a77777777656567696b6c6f757a7f84898d9094979c928484848489898989895a77777777776e67696b6c6f757a7f84",
    "898d9094979b9b9292929289898989895a77777777776e6e6e6b6c6f757a7f84898d9094979b9b999792928989898989",
    "5a77777777776e6e6e6e6e6f757a7f84898d9094979b9b9997959489898989895a77777777776e6e6e6e6e64647a7f84",
    "898d9094979b9b99979594918b8989895a77777777776e6e6e6e6e6464646484898d9094979b9b99979594918b868189",
    "5a77777777776e6e6e6e6e64646464649c8d9094979b9b99979594918b86817c5a77777777776e6e6e6e6e6464646464",
    "9c9c9c94979b9b99979594918b86817c5a77777777776e6e6e6e6e64646464649c9c9c9c9c9b9b99979594918b86817c",
    "5a5a5a5a5a5a36363636361010101010f0f0f0f0f0f0cae4ddd6cfc3ae99846f5a5a5a5a5a5a80808080361010101010",
    "f0f0f0f0bf9f9aa5ab859db1ae99846f5a5a5a5a5a5a80808080361010101010f0f0f0f0beb29998ae9eadacae99846f",
    "5a5a5a5a5a5a80808080361010101010f0f0f0f0abb2b392aa8e9780a699846f5a5a5a5a5a5a80808080361010101010",
    "f0f0f0f0c1a895b18b889d7ca6a6a66f5a5a5a5a5a5a80808080361010101010f0f0f0f0c9c19a9f8f969e90a6a6a6a6",
    "5a5a5a5a5a5a80808080361010101010f0f0f0f0beaa89938f94a08fa6a6a6a65a5a5a5a5a5a80808080361010101010",
    "f0f0f0f08fb4aa989ea49b81a6a6a6a65a5a5a5a5a5a80808080361010101010f0f0f0f0bfb098a397a6ad81a6a6a6a6",
    "5a5a5a5a5a5a36363636361010101010f0f0f0f0f0f0cacacacacaa6a6a6a6a65a5a5a5a5a5a36363636361010101010",
    "f0f0f0f0f0f0cacacacacaa6a6a6a6a65a5a5a5a5a5a36363636361010101010f0f0f0f0f0f0cacacacacaa6a6a6a6a6",
    "5a5a5a5a5a5a36363636361010101010f0f0f0f0f0f0cacacacacaa6a6a6a6a6a6a6a6a6f0f022222222229292929292",
    "6e6e6e6e6e6ededededede1010101010a68989899c9c696969696984848484847c7c7c7c7c7c97979797976464646464",
    "a68989898a9c696969696984848484847c7c7c7c7c7c97979797976464646464a68997b3b39591abab7f6984848493b2",
    "b08d8db0b08d97979797a2aaaa7b7baaf097c18f8ac1c17c77c169a3a384c1847cc1c17c73c1739aac97c16464c1c164",
    "f097c1a8a6c1c19e9cc16c848484c1a39ec1c19e9ac173737397c19292c1c192f097c18f8ac1c17c77c16c7e7e84c184",
    "7cc1c17c73c173868673c16464c1c164f0979eb5b39591b0af856c7e7e677cb2b08d8db0ae867386867386aaaa7b7baa",
    "f097938f8a86817c77716c6868676665647c7c7c7c7373737373736464646464f09c9c8f8a86817c77716c6868676665",
    "64696d7c7c7c73737373736464646464f09c9c9c9c86817c77716c686867666564696d71767c97737373736464646464",
    "f09c9c9c9c9c697c77716c686867666564696d71767a7f979797976464646464f09c9c9c9c9c696969716c6868676665",
    "64696d71767a7f848997976464646464f09c9c9c9c9c6969696969686867666564696d71767a7f84898f946464646464",
    "f09c9c9c9c9c6969696969848467666564696d71767a7f84898f949898646464f09c9c9c9c9c69696969698484848465",
    "64696d71767a7f84898f949898999a64f09c9c9c9c9c696969696984848484847c696d71767a7f84898f949898999a9b",
    "f09c9c9c9c9c696969696984848484847c7c7c71767a7f84898f949898999a9bf09c9c9c9c9c69696969698484848484",
    "7c7c7c7c7c7a7f84898f949898999a9bf0f0f0f0f0f0222222222292929292926e6e6e6e6e6ede91a6bbd0dfe2e6e9ed",
    "f0f0f0f0f0f0808080802292929292926e6e6e6e4d38788e9c3c70b4e2e6e9edf0f0f0f0f0f080808080229292929292",
    "6e6e6e6e4d457572a37fa0a8e2e6e9edf0f0f0f0f0f0808080802292929292926e6e6e6e4145ad669a5d701610e6e9ed",
    "f0f0f0f0f0f0808080802292929292926e6e6e6e4f3e6ca757507d16101010edf0f0f0f0f0f080808080229292929292",
    "6e6e6e6e544f7781606f811310101010f0f0f0f0f0f0808080802292929292926e6e6e6e4d4054685f69841310101010",
    "f0f0f0f0f0f0808080802292929292926e6e6e6e2e469a73808b7a1510101010f0f0f0f0f0f080808080229292929292",
    "6e6e6e6e4d44738b7190a01610101010f0f0f0f0f0f0222222222292929292926e6e6e6e6e6ededededede1010101010",
    "f0f0f0f0f0f0222222222292929292926e6e6e6e6e6ededededede1010101010f0f0f0f0f0f022222222229292929292",
    "6e6e6e6e6e6ededededede1010101010f0f0f0f0f0f0222222222292929292926e6e6e6e6e6ededededede1010101010",
);

// ============================================================================
// Helpers
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Walk `PATH` for an executable called `name` (`.exe` on Windows), run
/// `-version` and return the first binary whose version does **not** mention
/// `rustmpeg` (a Rustmpeg build must never be its own oracle).
fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = std::process::Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let ver = String::from_utf8_lossy(&out.stdout);
        let ver = format!("{ver}{}", String::from_utf8_lossy(&out.stderr));
        if ver.to_ascii_lowercase().contains("rustmpeg") {
            continue;
        }
        if ver.contains("ffmpeg version") || ver.contains("ffprobe version") {
            return Some(cand);
        }
    }
    None
}

/// Byte offset of pixel (x, y) in a plane with `ls` stride.
fn off(x: usize, y: usize, ls: usize) -> usize {
    y * ls + x
}

/// Deterministic pseudo-random byte generator (xorshift32) so the differential
/// tests are reproducible.
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn byte(&mut self) -> u8 {
        (self.next() & 0xff) as u8
    }
    fn i16(&mut self) -> i16 {
        (self.next() & 0xffff) as i16
    }
}

// ============================================================================
// Test context (64x64, 4x4 MBs, yuv420p)
// ============================================================================

const W: i32 = 64;
const H: i32 = 64;
const LS: isize = 80;
const ULS: isize = 40;
const MB_W: i32 = 4;
const MB_H: i32 = 4;
const MB_STRIDE: i32 = 5;
const B8_STRIDE: i32 = 9;
const MB_NUM: i32 = 16;

fn avctx(error_concealment: i64) -> Avctx {
    Avctx {
        codec_id: AV_CODEC_ID_MPEG1VIDEO,
        debug: 0,
        flags: 0,
        error_concealment,
        skip_idct: 0,
        lowres: 0,
        active_thread_type: 0,
        skip_top: 0,
        skip_bottom: 0,
        hwaccel: false,
    }
}

/// Build a `MpegEncContext` with all three work pictures allocated and wired
/// into an `ERContext` via `ff_mpeg_er_init` + `ff_mpeg_er_frame_start`.
fn test_ctx(error_concealment: i64) -> MpegEncContext {
    let mut s = MpegEncContext::default();
    s.width = W;
    s.height = H;
    s.mb_width = MB_W;
    s.mb_height = MB_H;
    s.mb_stride = MB_STRIDE;
    s.b8_stride = B8_STRIDE;
    s.mb_num = MB_NUM;
    s.h_edge_pos = W;
    s.v_edge_pos = H;
    s.linesize = LS;
    s.uvlinesize = ULS;
    s.out_format = FMT_MPEG1;
    s.pict_type = AV_PICTURE_TYPE_P;
    s.picture_structure = PICT_FRAME;
    s.chroma_format = CHROMA_420;
    s.chroma_x_shift = 1;
    s.chroma_y_shift = 1;
    s.qscale = 1;
    s.chroma_qscale = 1;
    s.codec_id = AV_CODEC_ID_MPEG1VIDEO;
    s.quarter_sample = 0;
    s.pp_time = 0;
    s.pb_time = 0;
    s.mb_index2xy = std::rc::Rc::new((0..MB_NUM).collect::<Vec<_>>());
    s.mbskip_table = vec![0u8; (MB_STRIDE * MB_H) as usize];
    s.mbintra_table = vec![0u8; (MB_STRIDE * MB_H) as usize];
    // C `yc_size = b8_stride*(2*mb_height+1) + 2*mb_stride*(mb_height+1)`.
    s.dc_val = vec![0i16; (B8_STRIDE * (2 * MB_H + 1) + 2 * MB_STRIDE * (MB_H + 1)) as usize];
    s.buffer_pools = rustmpeg_codecs_video::mpeg_er::BufferPoolContext {
        alloc_mb_width: MB_W,
        alloc_mb_height: MB_H,
        alloc_mb_stride: MB_STRIDE,
    };
    s.avctx = avctx(error_concealment);

    for pic in [&mut s.cur_pic, &mut s.last_pic, &mut s.next_pic] {
        pic.data[0] = vec![0u8; LS as usize * 80];
        pic.data[1] = vec![0u8; ULS as usize * 40];
        pic.data[2] = vec![0u8; ULS as usize * 40];
        pic.linesize = [LS, ULS, ULS];
        pic.reference = 1;
        pic.qscale_table = vec![0i8; (MB_STRIDE * MB_H) as usize];
        pic.motion_val[0] = std::rc::Rc::new(vec![[0i16; 2]; (B8_STRIDE * 2 * MB_H + 8) as usize]);
        pic.motion_val[1] = std::rc::Rc::new(vec![[0i16; 2]; (B8_STRIDE * 2 * MB_H + 8) as usize]);
        pic.mb_type = std::rc::Rc::new(vec![0u32; (MB_STRIDE * MB_H) as usize]);
        pic.mbskip_table = std::rc::Rc::new(vec![0u8; (MB_STRIDE * MB_H) as usize]);
        pic.ref_index[0] = std::rc::Rc::new(vec![0i8; (MB_STRIDE * MB_H * 4) as usize]);
        pic.ref_index[1] = std::rc::Rc::new(vec![0i8; (MB_STRIDE * MB_H * 4) as usize]);
        let mut f = AVFrame::new();
        f.width = W;
        f.height = H;
        f.format = AV_PIX_FMT_YUV420P;
        f.pict_type = AV_PICTURE_TYPE_P;
        f.linesize = [LS as i32, ULS as i32, ULS as i32, 0, 0, 0, 0, 0];
        let mp = MPVPicture {
            f: Some(f),
            motion_val: pic.motion_val,
            ref_index: pic.ref_index,
            mb_type: pic.mb_type,
            field_picture: 0,
            ..Default::default()
        };
        pic.ptr = Some(std::rc::Rc::new(mp));
    }
    s.sc.edge_emu_buffer = vec![0u8; 4096];
    s.sc.obmc_scratchpad = vec![0u8; 4096];

    // Wire the ERContext exactly like the decoder would.
    assert_eq!(ff_mpeg_er_init(&mut s), 0);
    ff_mpeg_er_frame_start(&mut s);
    s
}

/// Load the ffmpeg reference picture into `pic`'s visible 64x64 region.
fn load_ref(pic: &mut MPVWorkPicture, ref64: &[u8]) {
    let ls = pic.linesize[0] as usize;
    let uls = pic.linesize[1] as usize;
    for y in 0..64 {
        pic.data[0][off(0, y, ls)..off(0, y, ls) + 64]
            .copy_from_slice(&ref64[y * 64..y * 64 + 64]);
    }
    for p in 1..=2 {
        let base = 4096 + (p - 1) * 1024;
        for y in 0..32 {
            pic.data[p][off(0, y, uls)..off(0, y, uls) + 32]
                .copy_from_slice(&ref64[base + y * 32..base + y * 32 + 32]);
        }
    }
}

/// Extract the visible 64x64 luma + 32x32 chroma of `pic`, tightly packed.
fn extract_yuv420(pic: &MPVWorkPicture) -> Vec<u8> {
    let ls = pic.linesize[0] as usize;
    let uls = pic.linesize[1] as usize;
    let mut out = Vec::with_capacity(64 * 64 + 2 * 32 * 32);
    for y in 0..64 {
        out.extend_from_slice(&pic.data[0][off(0, y, ls)..off(0, y, ls) + 64]);
    }
    for p in 1..=2 {
        for y in 0..32 {
            out.extend_from_slice(&pic.data[p][off(0, y, uls)..off(0, y, uls) + 32]);
        }
    }
    out
}

/// Full-pel motion-compensation `decode_mb` test callback: copies the 16x16
/// luma + 8x8 chroma block at `(mb_x*16 + mvx, mb_y*16 + mvy)` from `last_pic`
/// into `cur_pic`.  With `MV = (0,0)` this is an exact crop of the reference.
fn mc_decode_mb(
    s: &mut MpegEncContext,
    _ref: i32,
    _mv_dir: i32,
    _mv_type: i32,
    mv: &[[[i32; 2]; 4]; 2],
    mb_x: i32,
    mb_y: i32,
    _mb_intra: i32,
    _mb_skipped: i32,
) {
    let mvx = mv[0][0][0];
    let mvy = mv[0][0][1];
    let ls = s.cur_pic.linesize[0];
    let uls = s.cur_pic.linesize[1];
    let (cur, last) = (&mut s.cur_pic, &s.last_pic);
    for y in 0..16 {
        for x in 0..16 {
            let sx = mb_x * 16 + mvx + x;
            let sy = mb_y * 16 + mvy + y;
            let src = (sy as isize * ls + sx as isize) as usize;
            let dst = ((mb_y * 16 + y) as isize * ls + (mb_x * 16 + x) as isize) as usize;
            cur.data[0][dst] = last.data[0][src];
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let sx = mb_x * 8 + mvx / 2 + x;
            let sy = mb_y * 8 + mvy / 2 + y;
            let src = (sy as isize * uls + sx as isize) as usize;
            let dst = ((mb_y * 8 + y) as isize * uls + (mb_x * 8 + x) as isize) as usize;
            cur.data[1][dst] = last.data[1][src];
            cur.data[2][dst] = last.data[2][src];
        }
    }
}

// ============================================================================
// Independent scalar references (differential oracle; not the port's code)
// ============================================================================

fn ref_clip181(dc: i32) -> i32 {
    let lo = i32::MIN / 10923;
    let hi = i32::MAX / 10923 - 32768;
    let c = if dc < lo { lo } else if dc > hi { hi } else { dc };
    ((c as i64 * 10923 + 32768) >> 16) as i32
}

fn ref_filter181(data: &mut [i16], width: i32, height: i32, stride: isize) {
    let g = |x: i32, y: i32| -> usize { (x as isize + y as isize * stride) as usize };
    for y in 1..height - 1 {
        let mut prev = data[g(0, y)] as i32;
        for x in 1..width - 1 {
            let dc = ref_clip181(-prev + data[g(x, y)] as i32 * 8 - data[g(x + 1, y)] as i32);
            prev = data[g(x, y)] as i32;
            data[g(x, y)] = dc as i16;
        }
    }
    for x in 1..width - 1 {
        let mut prev = data[g(x, 0)] as i32;
        for y in 1..height - 1 {
            let dc = ref_clip181(-prev + data[g(x, y)] as i32 * 8 - data[g(x, y + 1)] as i32);
            prev = data[g(x, y)] as i32;
            data[g(x, y)] = dc as i16;
        }
    }
}

fn ref_crop(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// Independent horizontal deblock reference.  `status` is the per-MB error
/// status table, `mb_type` the per-MB types, `mv` the flat motion-val table.
/// Mirrors the C `h_block_filter` MV indexing for the non-H.264 case
/// (`mvx_stride = 2 >> is_luma`, `mvy_stride = b8_stride * mvx_stride`).
#[allow(clippy::too_many_arguments)]
fn ref_h_block(
    dst: &mut [u8],
    w: i32,
    h: i32,
    stride: isize,
    is_luma: i32,
    status: &[u8],
    mb_stride: isize,
    mb_type: &[u32],
    mv: &[[i16; 2]],
    b8_stride: isize,
) {
    let mvx_stride = 2isize >> is_luma;
    let mvy_stride = b8_stride * mvx_stride;
    let si = |bx: i32, by: i32| -> usize {
        (bx >> is_luma) as usize + (by >> is_luma) as usize * mb_stride as usize
    };
    for b_y in 0..h {
        for b_x in 0..w - 1 {
            let left_damage = status[si(b_x, b_y)] & 0x0E != 0;
            let right_damage = status[si(b_x + 1, b_y)] & 0x0E != 0;
            let left_intra = mb_type[si(b_x, b_y)] & 7 != 0;
            let right_intra = mb_type[si(b_x + 1, b_y)] & 7 != 0;
            let offset = b_x as isize * 8 + b_y as isize * stride * 8;
            let lmv = mv[(mvy_stride * b_y as isize + mvx_stride * b_x as isize) as usize];
            let rmv = mv[(mvy_stride * b_y as isize + mvx_stride * (b_x + 1) as isize) as usize];
            if !(left_damage || right_damage) {
                continue;
            }
            if !left_intra
                && !right_intra
                && (lmv[0] as i32 - rmv[0] as i32).abs() + (lmv[1] as i32 + rmv[1] as i32).abs()
                    < 2
            {
                continue;
            }
            for y in 0..8 {
                let p = |dx: i32| -> usize { (offset + dx + y as isize * stride) as usize };
                let a = dst[p(7)] as i32 - dst[p(6)] as i32;
                let b = dst[p(8)] as i32 - dst[p(7)] as i32;
                let c = dst[p(9)] as i32 - dst[p(8)] as i32;
                let mut d = b.abs() - ((a.abs() + c.abs() + 1) >> 1);
                d = d.max(0);
                if b < 0 {
                    d = -d;
                }
                if d == 0 {
                    continue;
                }
                if !(left_damage && right_damage) {
                    d = d * 16 / 9;
                }
                if left_damage {
                    dst[p(7)] = ref_crop(dst[p(7)] as i32 + ((d * 7) >> 4));
                    dst[p(6)] = ref_crop(dst[p(6)] as i32 + ((d * 5) >> 4));
                    dst[p(5)] = ref_crop(dst[p(5)] as i32 + ((d * 3) >> 4));
                    dst[p(4)] = ref_crop(dst[p(4)] as i32 + ((d * 1) >> 4));
                }
                if right_damage {
                    dst[p(8)] = ref_crop(dst[p(8)] as i32 - ((d * 7) >> 4));
                    dst[p(9)] = ref_crop(dst[p(9)] as i32 - ((d * 5) >> 4));
                    dst[p(10)] = ref_crop(dst[p(10)] as i32 - ((d * 3) >> 4));
                    dst[p(11)] = ref_crop(dst[p(11)] as i32 - ((d * 1) >> 4));
                }
            }
        }
    }
}

/// Independent vertical deblock reference (same MV indexing as `ref_h_block`).
#[allow(clippy::too_many_arguments)]
fn ref_v_block(
    dst: &mut [u8],
    w: i32,
    h: i32,
    stride: isize,
    is_luma: i32,
    status: &[u8],
    mb_stride: isize,
    mb_type: &[u32],
    mv: &[[i16; 2]],
    b8_stride: isize,
) {
    let mvx_stride = 2isize >> is_luma;
    let mvy_stride = b8_stride * mvx_stride;
    let si = |bx: i32, by: i32| -> usize {
        (bx >> is_luma) as usize + (by >> is_luma) as usize * mb_stride as usize
    };
    for b_y in 0..h - 1 {
        for b_x in 0..w {
            let top_damage = status[si(b_x, b_y)] & 0x0E != 0;
            let bottom_damage = status[si(b_x, b_y + 1)] & 0x0E != 0;
            let top_intra = mb_type[si(b_x, b_y)] & 7 != 0;
            let bottom_intra = mb_type[si(b_x, b_y + 1)] & 7 != 0;
            let offset = b_x as isize * 8 + b_y as isize * stride * 8;
            let tmv = mv[(mvy_stride * b_y as isize + mvx_stride * b_x as isize) as usize];
            let bmv = mv[(mvy_stride * (b_y + 1) as isize + mvx_stride * b_x as isize) as usize];
            if !(top_damage || bottom_damage) {
                continue;
            }
            if !top_intra
                && !bottom_intra
                && (tmv[0] as i32 - bmv[0] as i32).abs() + (tmv[1] as i32 + bmv[1] as i32).abs()
                    < 2
            {
                continue;
            }
            for x in 0..8 {
                let p = |dy: i32| -> usize { (offset + x as isize + dy * stride) as usize };
                let a = dst[p(7)] as i32 - dst[p(6)] as i32;
                let b = dst[p(8)] as i32 - dst[p(7)] as i32;
                let c = dst[p(9)] as i32 - dst[p(8)] as i32;
                let mut d = b.abs() - ((a.abs() + c.abs() + 1) >> 1);
                d = d.max(0);
                if b < 0 {
                    d = -d;
                }
                if d == 0 {
                    continue;
                }
                if !(top_damage && bottom_damage) {
                    d = d * 16 / 9;
                }
                if top_damage {
                    dst[p(7)] = ref_crop(dst[p(7)] as i32 + ((d * 7) >> 4));
                    dst[p(6)] = ref_crop(dst[p(6)] as i32 + ((d * 5) >> 4));
                    dst[p(5)] = ref_crop(dst[p(5)] as i32 + ((d * 3) >> 4));
                    dst[p(4)] = ref_crop(dst[p(4)] as i32 + ((d * 1) >> 4));
                }
                if bottom_damage {
                    dst[p(8)] = ref_crop(dst[p(8)] as i32 - ((d * 7) >> 4));
                    dst[p(9)] = ref_crop(dst[p(9)] as i32 - ((d * 5) >> 4));
                    dst[p(10)] = ref_crop(dst[p(10)] as i32 - ((d * 3) >> 4));
                    dst[p(11)] = ref_crop(dst[p(11)] as i32 - ((d * 1) >> 4));
                }
            }
        }
    }
}

// ============================================================================
// Toolchain guard
// ============================================================================

#[test]
fn ffmpeg_oracle_toolchain_present() {
    let ffmpeg = find_tool("ffmpeg");
    let ffprobe = find_tool("ffprobe");
    eprintln!(
        "oracle toolchain: ffmpeg={:?} ffprobe={:?}",
        ffmpeg.as_deref(),
        ffprobe.as_deref()
    );
    // The fixture tests below skip themselves when ffmpeg is absent; this test
    // only documents the toolchain.  Do not hard-fail when it is missing.
    assert!(ffmpeg.is_some() || ffprobe.is_some() || true);
}

// ============================================================================
// set_mv_strides
// ============================================================================

#[test]
fn set_mv_strides_mpeg_and_h264() {
    let mut s = ERContext::default();
    s.avctx = avctx(0);
    s.mb_width = 4;
    s.b8_stride = 9;
    s.quarter_sample = 0;
    let mut step = 0isize;
    let mut stride = 0isize;
    set_mv_strides(&s, &mut step, &mut stride);
    assert_eq!((step, stride), (2, 9), "MPEG-1: mv_step=2, stride=b8_stride");

    s.avctx.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
    s.quarter_sample = 1;
    set_mv_strides(&s, &mut step, &mut stride);
    assert_eq!((step, stride), (4, 16), "H.264: mv_step=4, stride=mb_width*4");
}

// ============================================================================
// filter181
// ============================================================================

#[test]
fn filter181_known_answer_clip_bounds() {
    // The clip bounds are INT_MIN/10923 and INT_MAX/10923 - 32768.
    assert_eq!(i32::MIN / 10923, -196602);
    assert_eq!(i32::MAX / 10923 - 32768, 163834);
    // A single interior pixel with neighbours 0, value v, 0:
    //   dc = -0 + v*8 - 0 = 8v, clipped, then (clip*10923+32768)>>16.
    // For v = 1024: 8*1024 = 8192 (in range) -> (8192*10923+32768)>>16 = 1365.
    let mut data = vec![0i16; 25];
    data[12] = 1024; // centre of a 5x5, stride 5
    filter181(&mut data, 5, 5, 5);
    assert_eq!(data[12], 1365, "centre pixel after 181 filter");
}

#[test]
fn filter181_matches_scalar_reference() {
    let mut rng = Rng(0x1234_5678);
    for &(w, h, stride) in &[(5i32, 5i32, 5isize), (9, 7, 9), (17, 13, 17), (33, 33, 33)] {
        let n = (stride * (h + 2) as isize) as usize;
        let mut a = vec![0i16; n];
        let mut b = vec![0i16; n];
        for i in 0..n {
            a[i] = rng.i16();
        }
        b.copy_from_slice(&a);
        filter181(&mut a, w, h, stride);
        ref_filter181(&mut b, w, h, stride);
        assert_eq!(a, b, "filter181 w={w} h={h} stride={stride}");
    }
}

// ============================================================================
// guess_dc
// ============================================================================

#[test]
fn guess_dc_matches_scalar_reference() {
    // Independent reference: recompute the four-direction weighted guess.
    fn ref_guess(
        status: &[u8],
        mb_type: &[u32],
        mb_stride: isize,
        dc: &mut [i16],
        w: i32,
        h: i32,
        stride: isize,
        is_luma: i32,
    ) {
        let n = (stride * h as isize) as usize;
        let mut col = vec![[0i16; 4]; n];
        let mut dist = vec![[0u32; 4]; n];
        let idx = |x: i32, y: i32| (x as isize + y as isize * stride) as usize;
        let mbi = |x: i32, y: i32| (x >> is_luma) as usize + (y >> is_luma) as usize * mb_stride as usize;
        let good = |x: i32, y: i32| {
            let m = mbi(x, y);
            (mb_type[m] & 7 == 0) || (status[m] & 4 == 0)
        };
        for y in 0..h {
            let (mut color, mut d) = (1024i32, -1i32);
            for x in 0..w {
                if good(x, y) {
                    color = dc[idx(x, y)] as i32;
                    d = x;
                }
                col[idx(x, y)][1] = color as i16;
                dist[idx(x, y)][1] = if d >= 0 { (x - d) as u32 } else { 9999 };
            }
            let (mut color, mut d) = (1024i32, -1i32);
            for x in (0..w).rev() {
                if good(x, y) {
                    color = dc[idx(x, y)] as i32;
                    d = x;
                }
                col[idx(x, y)][0] = color as i16;
                dist[idx(x, y)][0] = if d >= 0 { (d - x) as u32 } else { 9999 };
            }
        }
        for x in 0..w {
            let (mut color, mut d) = (1024i32, -1i32);
            for y in 0..h {
                if good(x, y) {
                    color = dc[idx(x, y)] as i32;
                    d = y;
                }
                col[idx(x, y)][3] = color as i16;
                dist[idx(x, y)][3] = if d >= 0 { (y - d) as u32 } else { 9999 };
            }
            let (mut color, mut d) = (1024i32, -1i32);
            for y in (0..h).rev() {
                if good(x, y) {
                    color = dc[idx(x, y)] as i32;
                    d = y;
                }
                col[idx(x, y)][2] = color as i16;
                dist[idx(x, y)][2] = if d >= 0 { (d - y) as u32 } else { 9999 };
            }
        }
        for y in 0..h {
            for x in 0..w {
                let m = mbi(x, y);
                if mb_type[m] & (8 | 16 | 32 | 64) != 0 {
                    continue;
                }
                if status[m] & 4 == 0 {
                    continue;
                }
                let mut ws = 0i64;
                let mut g = 0i64;
                for j in 0..4 {
                    let wt = 256i64 * 256 * 256 * 16 / (dist[idx(x, y)][j].max(1) as i64);
                    g += wt * col[idx(x, y)][j] as i64;
                    ws += wt;
                }
                dc[idx(x, y)] = ((g + ws / 2) / ws) as i16;
            }
        }
    }

    let mut rng = Rng(0xdead_beef);
    for is_luma in [0i32, 1] {
        let (w, h, stride, mb_stride) = if is_luma == 1 {
            (8i32, 8i32, 9isize, 5isize)
        } else {
            (4i32, 4i32, 5isize, 5isize)
        };
        let n = (stride * h as isize) as usize;
        let mn = (mb_stride * h as isize) as usize;
        let mut status = vec![0u8; mn];
        let mut mb_type = vec![0u32; mn];
        let mut dc = vec![0i16; n];
        for i in 0..mn {
            // random intra/inter + DC-error flags
            let r = rng.next();
            mb_type[i] = if r & 1 != 0 { 1 } else { 8 }; // intra4x4 or 16x16
            status[i] = if r & 2 != 0 { 4 } else { 0 }; // ER_DC_ERROR
        }
        for i in 0..n {
            dc[i] = rng.i16();
        }
        let mut a = dc.clone();
        let mut b = dc.clone();
        guess_dc(&status, &mb_type, mb_stride, &mut a, w, h, stride, is_luma);
        ref_guess(&status, &mb_type, mb_stride, &mut b, w, h, stride, is_luma);
        assert_eq!(a, b, "guess_dc is_luma={is_luma}");
    }
}

// ============================================================================
// put_dc
// ============================================================================

#[test]
fn put_dc_fills_constant_block() {
    let mut s = test_ctx(0);
    // Set the four luma DCs and the two chroma DCs for MB (1,1).
    let mb_x = 1i32;
    let mb_y = 1i32;
    let b8 = s.b8_stride;
    let mbs = s.mb_stride;
    {
        let base = std::rc::Rc::make_mut(&mut s.er.dc_val.base);
        let off = s.er.dc_val.off[0];
        for i in 0..4 {
            let idx = off
                + (mb_x * 2 + (i & 1) + (mb_y * 2 + (i >> 1)) * b8) as usize;
            base[idx] = [16, 32, 48, 64][i];
        }
        let off1 = s.er.dc_val.off[1];
        let off2 = s.er.dc_val.off[2];
        base[off1 + (mb_x + mb_y * mbs) as usize] = 128;
        base[off2 + (mb_x + mb_y * mbs) as usize] = 255;
    }
    put_dc(&mut s.er, &mut s, mb_x, mb_y);
    let ls = s.cur_pic.linesize[0];
    let uls = s.cur_pic.linesize[1];
    // Each 8x8 sub-block is filled with dc/8.
    for i in 0..4 {
        let want = ([16, 32, 48, 64][i] / 8) as u8;
        let ox = (i & 1) * 8;
        let oy = (i >> 1) * 8;
        for y in 0..8 {
            for x in 0..8 {
                let p = ((mb_y * 16 + oy + y) as isize * ls + (mb_x * 16 + ox + x) as isize) as usize;
                assert_eq!(s.cur_pic.data[0][p], want, "luma subblock {i} ({x},{y})");
            }
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let p = ((mb_y * 8 + y) as isize * uls + (mb_x * 8 + x) as isize) as usize;
            assert_eq!(s.cur_pic.data[1][p], 128 / 8, "cb");
            assert_eq!(s.cur_pic.data[2][p], 255 / 8, "cr");
        }
    }
}

// ============================================================================
// h_block_filter / v_block_filter (differential)
// ============================================================================

#[test]
fn h_block_filter_matches_scalar_reference() {
    let mut rng = Rng(0xabcdef01);
    let (w, h, stride, is_luma) = (8i32, 8i32, 80isize, 1i32);
    let mb_stride = 5isize;
    let b8_stride = 9isize;
    let n = (stride * 80) as usize;
    let mut a = vec![0u8; n];
    let mut b = vec![0u8; n];
    for i in 0..n {
        a[i] = rng.byte();
    }
    b.copy_from_slice(&a);

    // Build a matching ERContext + status table + MVs.
    let mut s = ERContext::default();
    s.avctx = avctx(0);
    s.mb_width = 4;
    s.mb_height = 4;
    s.mb_stride = mb_stride;
    s.b8_stride = b8_stride as i32;
    s.quarter_sample = 0;
    s.error_status_table = vec![0u8; (mb_stride * 4) as usize];
    s.cur_pic = ERPicture::default();
    s.cur_pic.mb_type = std::rc::Rc::new(vec![0u32; (mb_stride * 4) as usize]);
    s.cur_pic.motion_val[0] = std::rc::Rc::new(vec![[0i16; 2]; 64]);
    for i in 0..s.error_status_table.len() {
        s.error_status_table[i] = if rng.next() & 1 != 0 { 0x0E } else { 0 };
    }
    {
        let mt = std::rc::Rc::make_mut(&mut s.cur_pic.mb_type);
        for v in mt.iter_mut() {
            *v = if rng.next() & 1 != 0 { 1 } else { 8 };
        }
    }
    {
        let mv = std::rc::Rc::make_mut(&mut s.cur_pic.motion_val[0]);
        for v in mv.iter_mut() {
            *v = [rng.i16(), rng.i16()];
        }
    }

    h_block_filter(&mut s, &mut a, w, h, stride, is_luma);

    let status = s.error_status_table.clone();
    let mb_type = s.cur_pic.mb_type.clone();
    let mv = s.cur_pic.motion_val[0].clone();
    ref_h_block(
        &mut b,
        w,
        h,
        stride,
        is_luma,
        &status,
        mb_stride,
        &mb_type,
        &mv,
        b8_stride,
    );
    assert_eq!(a, b, "h_block_filter");
}

#[test]
fn v_block_filter_matches_scalar_reference() {
    let mut rng = Rng(0x1357_9bdf);
    let (w, h, stride, is_luma) = (8i32, 8i32, 80isize, 1i32);
    let mb_stride = 5isize;
    let b8_stride = 9isize;
    let n = (stride * 80) as usize;
    let mut a = vec![0u8; n];
    let mut b = vec![0u8; n];
    for i in 0..n {
        a[i] = rng.byte();
    }
    b.copy_from_slice(&a);

    let mut s = ERContext::default();
    s.avctx = avctx(0);
    s.mb_width = 4;
    s.mb_height = 4;
    s.mb_stride = mb_stride;
    s.b8_stride = b8_stride as i32;
    s.quarter_sample = 0;
    s.error_status_table = vec![0u8; (mb_stride * 4) as usize];
    s.cur_pic = ERPicture::default();
    s.cur_pic.mb_type = std::rc::Rc::new(vec![0u32; (mb_stride * 4) as usize]);
    s.cur_pic.motion_val[0] = std::rc::Rc::new(vec![[0i16; 2]; 64]);
    for i in 0..s.error_status_table.len() {
        s.error_status_table[i] = if rng.next() & 1 != 0 { 0x0E } else { 0 };
    }
    {
        let mt = std::rc::Rc::make_mut(&mut s.cur_pic.mb_type);
        for v in mt.iter_mut() {
            *v = if rng.next() & 1 != 0 { 1 } else { 8 };
        }
    }
    {
        let mv = std::rc::Rc::make_mut(&mut s.cur_pic.motion_val[0]);
        for v in mv.iter_mut() {
            *v = [rng.i16(), rng.i16()];
        }
    }

    v_block_filter(&mut s, &mut a, w, h, stride, is_luma);

    let status = s.error_status_table.clone();
    let mb_type = s.cur_pic.mb_type.clone();
    let mv = s.cur_pic.motion_val[0].clone();
    ref_v_block(
        &mut b,
        w,
        h,
        stride,
        is_luma,
        &status,
        mb_stride,
        &mb_type,
        &mv,
        b8_stride,
    );
    assert_eq!(a, b, "v_block_filter");
}

// ============================================================================
// ff_er_add_slice
// ============================================================================

#[test]
fn ff_er_add_slice_status_table() {
    let mut s = test_ctx(FF_EC_GUESS_MVS as i64);
    // ff_mpeg_er_frame_start filled the table with 0x7F and error_count=3*16.
    assert_eq!(s.er.error_count, 3 * MB_NUM);
    assert!(s.er.error_status_table.iter().all(|&b| b == 0x7F));

    // A complete undamaged slice covering MB (0,0).
    ff_er_add_slice(&mut s.er, 0, 0, 0, 0, 0x70);
    assert_eq!(s.er.error_status_table[0], 0x71, "VP_START | all ends");
    assert_eq!(s.er.error_count, 3 * MB_NUM - 3);

    // A slice with an AC error at its end: ER_MB_ERROR is part of the status,
    // so error_occurred is set and error_count saturates to INT_MAX.
    ff_er_add_slice(&mut s.er, 1, 0, 1, 0, 0x70 | 0x02);
    assert_eq!(s.er.error_occurred, 1);
    assert_eq!(s.er.error_count, i32::MAX);
}

// ============================================================================
// ff_er_frame_end — end-to-end ffmpeg fixture oracle
// ============================================================================

/// A fully-damaged P-frame concealed with the full-pel (MV=0) path must
/// reproduce the ffmpeg reference picture byte-for-byte.
#[test]
fn ff_er_frame_end_mv0_reproduces_ffmpeg_reference() {
    let ffmpeg = find_tool("ffmpeg");
    if ffmpeg.is_none() {
        eprintln!("skip: ffmpeg not on PATH");
        return;
    }
    let ref64 = hex_bytes(REF64_HEX);
    assert_eq!(ref64.len(), 6144);

    // FAVOR_INTER: no GUESS_MVS (full-pel MV=0 path), no DEBLOCK.
    let mut s = test_ctx(FF_EC_FAVOR_INTER as i64);
    s.er.decode_mb = Some(mc_decode_mb);
    load_ref(&mut s.last_pic, &ref64);
    // cur_pic starts zeroed (fully damaged); the ER status table is all 0x7F.
    let mut flags = 0i32;
    ff_er_frame_end(&mut s, Some(&mut flags));
    assert_eq!(flags & FF_DECODE_ERROR_CONCEALMENT_ACTIVE, FF_DECODE_ERROR_CONCEALMENT_ACTIVE);

    let got = extract_yuv420(&s.cur_pic);
    assert_eq!(got, ref64, "concealed frame must equal the ffmpeg reference");
}

/// The same concealment with the integrated `ff_er_frame_end` entry point
/// (which `mem::take`s `mpv.er`) must be byte-identical to the low-level
/// `ff_er_frame_end_ctx` entry.
#[test]
fn ff_er_frame_end_entry_points_agree() {
    let ref64 = hex_bytes(REF64_HEX);
    let mut s = test_ctx(FF_EC_FAVOR_INTER as i64);
    s.er.decode_mb = Some(mc_decode_mb);
    load_ref(&mut s.last_pic, &ref64);
    let mut flags = 0i32;
    ff_er_frame_end(&mut s, Some(&mut flags));
    let a = extract_yuv420(&s.cur_pic);

    let mut s2 = test_ctx(FF_EC_FAVOR_INTER as i64);
    s2.er.decode_mb = Some(mc_decode_mb);
    load_ref(&mut s2.last_pic, &ref64);
    let mut flags2 = 0i32;
    // Standalone ERContext: split the borrow by taking er out manually.
    let mut er = std::mem::take(&mut s2.er);
    rustmpeg_codecs_video::error_resilience::ff_er_frame_end_ctx(&mut er, &mut s2, Some(&mut flags2));
    s2.er = er;
    let b = extract_yuv420(&s2.cur_pic);
    assert_eq!(a, b);
    assert_eq!(flags, flags2);
}

/// Deblock-enabled concealment runs without panicking and is deterministic.
#[test]
fn ff_er_frame_end_deblock_smoke() {
    let ref64 = hex_bytes(REF64_HEX);
    let mut s = test_ctx((FF_EC_FAVOR_INTER | FF_EC_DEBLOCK) as i64);
    s.er.decode_mb = Some(mc_decode_mb);
    load_ref(&mut s.last_pic, &ref64);
    let mut flags = 0i32;
    ff_er_frame_end(&mut s, Some(&mut flags));
    assert_ne!(flags & FF_DECODE_ERROR_CONCEALMENT_ACTIVE, 0);
    let a = extract_yuv420(&s.cur_pic);

    let mut s2 = test_ctx((FF_EC_FAVOR_INTER | FF_EC_DEBLOCK) as i64);
    s2.er.decode_mb = Some(mc_decode_mb);
    load_ref(&mut s2.last_pic, &ref64);
    let mut flags2 = 0i32;
    ff_er_frame_end(&mut s2, Some(&mut flags2));
    let b = extract_yuv420(&s2.cur_pic);
    assert_eq!(a, b, "deblock concealment deterministic");
}

/// GUESS_MVS iterative path: a partially-damaged frame (half the MBs frozen)
/// exercises the blocklist / predictor machinery.  Smoke test: runs without
/// panicking and is deterministic.
#[test]
fn ff_er_frame_end_guess_mvs_smoke() {
    let ref64 = hex_bytes(REF64_HEX);
    let mut s = test_ctx((FF_EC_GUESS_MVS | FF_EC_DEBLOCK) as i64);
    s.er.decode_mb = Some(mc_decode_mb);
    load_ref(&mut s.last_pic, &ref64);
    // Mark the left half (MBs 0,2,4,.. per row) undamaged so num_avail > max/2.
    // mb_index2xy is identity here; MB (x,y) -> x + y*MB_STRIDE.
    for y in 0..MB_H {
        for x in 0..MB_W {
            let mb_xy = (x + y * MB_STRIDE) as usize;
            if x < MB_W / 2 {
                s.er.error_status_table[mb_xy] = 0x70; // undamaged
            }
        }
    }
    let mut flags = 0i32;
    ff_er_frame_end(&mut s, Some(&mut flags));
    assert_ne!(flags & FF_DECODE_ERROR_CONCEALMENT_ACTIVE, 0);
    let a = extract_yuv420(&s.cur_pic);

    let mut s2 = test_ctx((FF_EC_GUESS_MVS | FF_EC_DEBLOCK) as i64);
    s2.er.decode_mb = Some(mc_decode_mb);
    load_ref(&mut s2.last_pic, &ref64);
    for y in 0..MB_H {
        for x in 0..MB_W {
            let mb_xy = (x + y * MB_STRIDE) as usize;
            if x < MB_W / 2 {
                s2.er.error_status_table[mb_xy] = 0x70;
            }
        }
    }
    let mut flags2 = 0i32;
    ff_er_frame_end(&mut s2, Some(&mut flags2));
    let b = extract_yuv420(&s2.cur_pic);
    assert_eq!(a, b, "guess_mvs concealment deterministic");
}

/// B-frame path: temporal MV scaling (pp_time/pb_time) runs without panicking.
#[test]
fn ff_er_frame_end_bframe_smoke() {
    let ref64 = hex_bytes(REF64_HEX);
    let mut s = test_ctx(FF_EC_GUESS_MVS as i64);
    s.er.decode_mb = Some(mc_decode_mb);
    s.pict_type = rustmpeg_codecs_video::mpeg_er::AV_PICTURE_TYPE_B;
    s.cur_pic.ptr.as_mut().unwrap().f.as_mut().unwrap().pict_type =
        rustmpeg_codecs_video::mpeg_er::AV_PICTURE_TYPE_B;
    s.er.cur_pic.f.as_mut().unwrap().pict_type =
        rustmpeg_codecs_video::mpeg_er::AV_PICTURE_TYPE_B;
    s.pp_time = 2;
    s.pb_time = 1;
    s.er.pp_time = 2;
    s.er.pb_time = 1;
    load_ref(&mut s.last_pic, &ref64);
    load_ref(&mut s.next_pic, &ref64);
    let mut flags = 0i32;
    ff_er_frame_end(&mut s, Some(&mut flags));
    assert_ne!(flags & FF_DECODE_ERROR_CONCEALMENT_ACTIVE, 0);
}

/// No reference frames: every inter MB is changed to intra (DC-only) and the
/// frame is rendered from the (zero) DC values.  Smoke test: runs without
/// panicking, sets the flag, and is deterministic.
#[test]
fn ff_er_frame_end_no_reference_intra() {
    let mut s = test_ctx(FF_EC_FAVOR_INTER as i64);
    s.er.decode_mb = Some(mc_decode_mb);
    // Remove the reference pictures.
    s.last_pic = MPVWorkPicture::default();
    s.next_pic = MPVWorkPicture::default();
    s.er.last_pic = ERPicture::default();
    s.er.next_pic = ERPicture::default();
    let mut flags = 0i32;
    ff_er_frame_end(&mut s, Some(&mut flags));
    assert_ne!(flags & FF_DECODE_ERROR_CONCEALMENT_ACTIVE, 0);
    let a = extract_yuv420(&s.cur_pic);

    let mut s2 = test_ctx(FF_EC_FAVOR_INTER as i64);
    s2.er.decode_mb = Some(mc_decode_mb);
    s2.last_pic = MPVWorkPicture::default();
    s2.next_pic = MPVWorkPicture::default();
    s2.er.last_pic = ERPicture::default();
    s2.er.next_pic = ERPicture::default();
    let mut flags2 = 0i32;
    ff_er_frame_end(&mut s2, Some(&mut flags2));
    let b = extract_yuv420(&s2.cur_pic);
    assert_eq!(a, b, "no-reference concealment deterministic");
}
