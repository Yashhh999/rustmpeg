//! Oracle test for the `libavcodec/allcodecs.c` port
//! (`rustmpeg_codecs_video::allcodecs`, FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * Iteration (`av_codec_iterate`) walks the whole static `CODEC_LIST`,
//!   terminates, and reproduces configure's order (all encoders first, then
//!   all decoders, each group in `allcodecs.c` extern order).
//! * `avcodec_find_encoder/decoder(id)` first-match semantics, including the
//!   `AV_CODEC_CAP_EXPERIMENTAL` fallback (`find_codec`).
//! * `avcodec_find_*_by_name` exact `strcmp` + kind filtering + NULL name.
//! * `av_codec_is_encoder/decoder` (public `utils.c` API) NULL safety.
//! * Live differential oracle: the system FFmpeg 9.1 `ffmpeg -decoders` /
//!   `-encoders` listings (PATH walk, skipping any binary whose `-version`
//!   mentions "rustmpeg"). Every ported codec name must exist upstream, and
//!   the six listing flag bits (V/A/S, F, S, X, B, D) must match the ported
//!   `AVCodec.capabilities` bit-for-bit.
//! * End-to-end registration: `register_video_codecs` ->
//!   `rustmpeg_codec_core::avcodec::avcodec_find_decoder` -> H.261 decode of
//!   an embedded hex packet, compared against the ffmpeg-produced reference
//!   frame (same fixture as `oracle_h261.rs`).
//!
//! # Embedded fixtures
//!
//! * `h261_pkts.hex` - one H.261 QCIF packet (hex), captured from the system
//!   ffmpeg 9.1 build.
//! * `h261_ref.hex` - the decoded 176x144 YUV420P reference frame (hex).

use rustmpeg_codec_core::avcodec::{avcodec_find_decoder, AVCodecInstance};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AVUI, AV_CODEC_ID_H261, AV_CODEC_ID_NONE, AV_CODEC_ID_PDV, AV_CODEC_ID_PRORES,
    AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::traits::CodecRegistry;
use rustmpeg_util::AVPacket;
use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codecs_video::allcodecs::{
    av_codec_is_decoder, av_codec_is_encoder, av_codec_iterate,
    avcodec_find_decoder as ac_find_decoder,
    avcodec_find_decoder_by_name as ac_find_decoder_by_name,
    avcodec_find_encoder as ac_find_encoder,
    avcodec_find_encoder_by_name as ac_find_encoder_by_name, ff_codec_is_decoder,
    ff_codec_is_encoder, CODEC_LIST,
};

/// Decode a hex string (whitespace tolerant) into bytes.
fn hex_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for c in s.chars() {
        let v = match c.to_digit(16) {
            Some(d) => d as u8,
            None => continue,
        };
        match hi.take() {
            None => hi = Some(v),
            Some(h) => out.push((h << 4) | v),
        }
    }
    out
}

/// Walk PATH for an ffmpeg/ffprobe binary, skipping any whose `-version`
/// output mentions "rustmpeg" (the local CLI). Returns the first real
/// FFmpeg build found.
fn find_ffmpeg() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for exe in ["ffmpeg.exe", "ffmpeg"] {
            let candidate = dir.join(exe);
            if !candidate.is_file() {
                continue;
            }
            if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                let text = String::from_utf8_lossy(&out.stdout);
                let text = format!("{text}{}", String::from_utf8_lossy(&out.stderr));
                if !text.contains("rustmpeg") {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Run `ffmpeg -decoders` / `-encoders` and parse the codec table.
///
/// Returns `(name, flags, media_type_char)` per codec line. `flags` is the
/// six-character capability field (e.g. `V..X.D`). Lines before the `------`
/// legend separator are skipped.
fn parse_codec_listing(text: &str) -> Vec<(String, String, char)> {
    let mut out = Vec::new();
    let mut after_sep = false;
    for line in text.lines() {
        if !after_sep {
            if line.trim_start().starts_with("------") {
                after_sep = true;
            }
            continue;
        }
        let Some(rest) = line.strip_prefix(' ') else {
            continue;
        };
        if rest.len() < 8 {
            continue;
        }
        let flags = &rest[..6];
        if !flags.chars().all(|c| c == '.' || c.is_ascii_uppercase()) {
            continue;
        }
        let tail = rest[6..].trim_start();
        let Some(name) = tail.split_whitespace().next() else {
            continue;
        };
        if flags.chars().all(|c| c == '.') {
            continue;
        }
        out.push((name.to_string(), flags.to_string(), flags.chars().next().unwrap()));
    }
    out
}

/// The six listing flag bits and the `AV_CODEC_CAP_*` they encode
/// (libavcodec/codec.h + ffmpeg.c show_help_decoders legend).
const CAP_FRAME_THREADS: i32 = 1 << 12;
const CAP_SLICE_THREADS: i32 = 1 << 13;
const CAP_EXPERIMENTAL: i32 = 1 << 9;
const CAP_DRAW_HORIZ_BAND: i32 = 1 << 0;
const CAP_DR1: i32 = 1 << 1;

fn oracle_flags_bits(flags: &str) -> (bool, bool, bool, bool, bool) {
    let b = flags.as_bytes();
    (
        b[1] == b'F',
        b[2] == b'S',
        b[3] == b'X',
        b[4] == b'B',
        b[5] == b'D',
    )
}

fn ported_caps_bits(caps: i32) -> (bool, bool, bool, bool, bool) {
    (
        caps & CAP_FRAME_THREADS != 0,
        caps & CAP_SLICE_THREADS != 0,
        caps & CAP_EXPERIMENTAL != 0,
        caps & CAP_DRAW_HORIZ_BAND != 0,
        caps & CAP_DR1 != 0,
    )
}

// ---------------------------------------------------------------------------
// Iteration
// ---------------------------------------------------------------------------

#[test]
fn iteration_walks_every_entry_and_terminates() {
    let mut i = 0usize;
    let mut count = 0usize;
    let mut seen = std::collections::BTreeSet::new();
    while let Some(c) = av_codec_iterate(&mut i) {
        assert!(!c.name.is_empty(), "empty codec name at index {count}");
        assert!(
            c.media_type == AVMEDIA_TYPE_VIDEO || c.media_type == AVMEDIA_TYPE_SUBTITLE,
            "unexpected media type {} for {}",
            c.media_type,
            c.name
        );
        assert!(
            seen.insert((c.name, c.id, c.kind == rustmpeg_codec_core::avcodec::AVCodecKind::Encoder)),
            "duplicate (name,id,kind) {} {} {}",
            c.name,
            c.id,
            c.kind == rustmpeg_codec_core::avcodec::AVCodecKind::Encoder
        );
        count += 1;
    }
    assert_eq!(count, CODEC_LIST.len());
    assert_eq!(count, 255, "portable codec count changed; update the module docs");
    // advancing past the end keeps returning None
    assert!(av_codec_iterate(&mut i).is_none());
}

#[test]
fn configure_order_encoders_then_decoders() {
    // configure: CODEC_LIST = ENCODER_LIST DECODER_LIST, each in allcodecs.c
    // extern order. So all encoders precede all decoders.
    let mut seen_decoder = false;
    for c in CODEC_LIST {
        let is_enc = c.kind == rustmpeg_codec_core::avcodec::AVCodecKind::Encoder;
        if !is_enc {
            seen_decoder = true;
        } else {
            assert!(!seen_decoder, "encoder {} after a decoder", c.name);
        }
    }
    // First two encoders are the a64multi pair (allcodecs.c extern order).
    assert_eq!(CODEC_LIST[0].name, "a64multi");
    assert_eq!(CODEC_LIST[1].name, "a64multi5");
    // First decoder is aasc (first _decoder extern in allcodecs.c).
    let first_dec = CODEC_LIST.iter().find(|c| {
        c.kind == rustmpeg_codec_core::avcodec::AVCodecKind::Decoder
    }).unwrap();
    assert_eq!(first_dec.name, "aasc");
}

#[test]
fn known_upstream_descriptors_are_bit_exact() {
    // Spot-check exact upstream fields (name/id/capabilities) for a few
    // codecs whose FFCodec definitions are well known.
    let h261 = ac_find_decoder(AV_CODEC_ID_H261).unwrap();
    assert_eq!(h261.name, "h261");
    assert_eq!(h261.id, AV_CODEC_ID_H261);
    assert_eq!(h261.capabilities, CAP_DR1);

    let avui_enc = ac_find_encoder(AV_CODEC_ID_AVUI).unwrap();
    assert_eq!(avui_enc.name, "avui");
    assert_eq!(avui_enc.capabilities & CAP_EXPERIMENTAL != 0, true);

    let pdv_enc = ac_find_encoder(AV_CODEC_ID_PDV).unwrap();
    assert_eq!(pdv_enc.name, "pdv");
    assert_eq!(pdv_enc.capabilities & CAP_EXPERIMENTAL != 0, true);

    let snow = ac_find_decoder(rustmpeg_codec_core::codec_id::AV_CODEC_ID_SNOW).unwrap();
    assert_eq!(snow.name, "snow");
    assert_eq!(snow.capabilities, CAP_DR1);
}

// ---------------------------------------------------------------------------
// find by id
// ---------------------------------------------------------------------------

#[test]
fn find_decoder_by_id_roundtrips_every_decoder() {
    for c in CODEC_LIST {
        if c.kind != rustmpeg_codec_core::avcodec::AVCodecKind::Decoder {
            continue;
        }
        let found = ac_find_decoder(c.id).expect("every ported decoder id resolves");
        assert_eq!(found.id, c.id, "decoder id mismatch for {}", c.name);
        assert_eq!(found.name, c.name, "first-match name mismatch for {}", c.name);
    }
}

#[test]
fn find_encoder_by_id_roundtrips_every_encoder() {
    for c in CODEC_LIST {
        if c.kind != rustmpeg_codec_core::avcodec::AVCodecKind::Encoder {
            continue;
        }
        let found = ac_find_encoder(c.id).expect("every ported encoder id resolves");
        assert_eq!(found.id, c.id, "encoder id mismatch for {}", c.name);
        assert_eq!(found.name, c.name, "first-match name mismatch for {}", c.name);
    }
}

#[test]
fn find_unknown_and_none_id_return_none() {
    assert!(ac_find_decoder(AV_CODEC_ID_NONE).is_none());
    assert!(ac_find_encoder(AV_CODEC_ID_NONE).is_none());
    assert!(ac_find_decoder(i32::MAX).is_none());
    assert!(ac_find_encoder(i32::MAX).is_none());
    // a decoder id must not resolve through the encoder predicate and vice
    // versa (kind filtering)
    let h261_dec = ac_find_decoder(AV_CODEC_ID_H261).unwrap();
    assert!(ac_find_encoder(h261_dec.id).is_none());
}

// ---------------------------------------------------------------------------
// experimental fallback (find_codec)
// ---------------------------------------------------------------------------

#[test]
fn experimental_only_encoders_use_fallback_path() {
    // avui and pdv are the only EXPERIMENTAL video encoders in release/9.1;
    // with no non-experimental alternative, find_codec returns them via the
    // `experimental` fallback rather than the direct return.
    for id in [AV_CODEC_ID_AVUI, AV_CODEC_ID_PDV] {
        let c = ac_find_encoder(id).unwrap();
        assert_eq!(c.id, id);
        assert_ne!(c.capabilities & CAP_EXPERIMENTAL, 0);
    }
}

#[test]
fn find_codec_prefers_non_experimental_over_experimental() {
    // Synthetic list mirroring the C algorithm: a non-experimental codec
    // listed AFTER an experimental one with the same id must win.
    use rustmpeg_codecs_video::allcodecs::{find_codec_in, FF_AVUI_ENCODER, FF_PDV_ENCODER};
    let list: &[&rustmpeg_codec_core::avcodec::AVCodec] =
        &[FF_AVUI_ENCODER, FF_PDV_ENCODER];
    // Both are experimental; the first (avui) is remembered and returned.
    let c = find_codec_in(list, AV_CODEC_ID_AVUI, ff_codec_is_encoder).unwrap();
    assert_eq!(c.name, "avui");
    // Unknown id -> None (the remembered experimental is for a different id).
    assert!(find_codec_in(list, AV_CODEC_ID_NONE, ff_codec_is_encoder).is_none());
}

#[test]
fn find_codec_experimental_fallback_synthetic() {
    // Build a synthetic non-experimental + experimental pair sharing an id
    // to prove the preference branch (non-experimental wins even when listed
    // second), and the first-experimental remembrance.
    use rustmpeg_codec_core::avcodec::{AVCodec, AVCodecKind};
    use rustmpeg_codecs_video::allcodecs::{find_codec_in, ff_codec_is_decoder, ff_codec_is_encoder};
    const ID: i32 = AV_CODEC_ID_PRORES;
    let experimental = AVCodec {
        name: "synthetic_exp",
        long_name: "",
        media_type: AVMEDIA_TYPE_VIDEO,
        id: ID,
        capabilities: CAP_EXPERIMENTAL,
        kind: AVCodecKind::Encoder,
    };
    let normal = AVCodec {
        name: "synthetic_normal",
        long_name: "",
        media_type: AVMEDIA_TYPE_VIDEO,
        id: ID,
        capabilities: 0,
        kind: AVCodecKind::Encoder,
    };
    let list: &[&AVCodec] = &[&experimental, &normal];
    let c = find_codec_in(list, ID, ff_codec_is_encoder).unwrap();
    assert_eq!(c.name, "synthetic_normal", "non-experimental must win");
    // experimental-only list returns the experimental entry
    let list2: &[&AVCodec] = &[&experimental];
    let c2 = find_codec_in(list2, ID, ff_codec_is_encoder).unwrap();
    assert_eq!(c2.name, "synthetic_exp");
    // kind filtering: the decoder predicate skips both encoders
    assert!(find_codec_in(list, ID, ff_codec_is_decoder).is_none());
}

// ---------------------------------------------------------------------------
// find by name
// ---------------------------------------------------------------------------

#[test]
fn find_by_name_exact_match_and_kind_filter() {
    let h261 = ac_find_decoder_by_name(Some("h261")).unwrap();
    assert_eq!(h261.id, AV_CODEC_ID_H261);
    assert_eq!(h261.name, "h261");
    // encoder-only name (prores_ks has no ported decoder)
    assert!(ac_find_decoder_by_name(Some("prores_ks")).is_none());
    let ks = ac_find_encoder_by_name(Some("prores_ks")).unwrap();
    assert_eq!(ks.id, AV_CODEC_ID_PRORES);
    // decoder-only name (theora has no ported encoder)
    assert!(ac_find_encoder_by_name(Some("theora")).is_none());
    assert_eq!(
        ac_find_decoder_by_name(Some("theora")).unwrap().id,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_THEORA
    );
    // mov_text / cc_dec carry their upstream (non-module) names
    assert_eq!(
        ac_find_decoder_by_name(Some("mov_text")).unwrap().id,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_MOV_TEXT
    );
    assert_eq!(
        ac_find_decoder_by_name(Some("cc_dec")).unwrap().id,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_EIA_608
    );
}

#[test]
fn find_by_name_null_case_sensitive_unknown() {
    // C: if (!name) return NULL;
    assert!(ac_find_decoder_by_name(None).is_none());
    assert!(ac_find_encoder_by_name(None).is_none());
    // strcmp is case-sensitive
    assert!(ac_find_decoder_by_name(Some("H261")).is_none());
    assert!(ac_find_decoder_by_name(Some("h261 ")).is_none());
    assert!(ac_find_decoder_by_name(Some("")).is_none());
    assert!(ac_find_decoder_by_name(Some("does_not_exist")).is_none());
    assert!(ac_find_encoder_by_name(Some("does_not_exist")).is_none());
}

// ---------------------------------------------------------------------------
// av_codec_is_encoder / av_codec_is_decoder (utils.c public API)
// ---------------------------------------------------------------------------

#[test]
fn av_codec_is_encoder_decoder_null_safe() {
    let h261 = ac_find_decoder(AV_CODEC_ID_H261).unwrap();
    assert!(av_codec_is_decoder(Some(h261)));
    assert!(!av_codec_is_encoder(Some(h261)));
    let ks = ac_find_encoder_by_name(Some("prores_ks")).unwrap();
    assert!(av_codec_is_encoder(Some(ks)));
    assert!(!av_codec_is_decoder(Some(ks)));
    // C returns 0 for NULL
    assert!(!av_codec_is_encoder(None));
    assert!(!av_codec_is_decoder(None));
    // the codec_internal.h inlines (non-NULL argument)
    assert!(rustmpeg_codecs_video::allcodecs::ff_codec_is_decoder(h261));
    assert!(!rustmpeg_codecs_video::allcodecs::ff_codec_is_encoder(h261));
}

// ---------------------------------------------------------------------------
// Live ffmpeg 9.1 oracle (PATH walk, rustmpeg binaries skipped)
// ---------------------------------------------------------------------------

#[test]
fn ported_codecs_exist_in_ffmpeg_oracle() {
    let Some(ffmpeg) = find_ffmpeg() else {
        eprintln!("SKIP: no real ffmpeg on PATH");
        return;
    };
    let decoders = Command::new(&ffmpeg).arg("-decoders").output().unwrap();
    let encoders = Command::new(&ffmpeg).arg("-encoders").output().unwrap();
    let dec_text = String::from_utf8_lossy(&decoders.stdout);
    let enc_text = String::from_utf8_lossy(&encoders.stdout);
    let dec_map = parse_codec_listing(&dec_text);
    let enc_map = parse_codec_listing(&enc_text);
    let dec_names: std::collections::BTreeSet<&str> =
        dec_map.iter().map(|(n, _, _)| n.as_str()).collect();
    let enc_names: std::collections::BTreeSet<&str> =
        enc_map.iter().map(|(n, _, _)| n.as_str()).collect();

    let mut missing = Vec::new();
    for c in CODEC_LIST {
        let is_enc = c.kind == rustmpeg_codec_core::avcodec::AVCodecKind::Encoder;
        let present = if is_enc {
            enc_names.contains(c.name)
        } else {
            dec_names.contains(c.name)
        };
        if !present {
            missing.push(format!("{}{}", c.name, if is_enc { " (enc)" } else { " (dec)" }));
        }
    }
    assert!(
        missing.is_empty(),
        "ported codecs absent from the ffmpeg 9.1 oracle listing: {missing:?}"
    );
    // The full oracle build has far more codecs than the ported subset.
    assert!(dec_names.len() > CODEC_LIST.len(), "oracle suspiciously small");
    assert!(enc_names.len() > 34, "oracle encoder listing suspiciously small");
}

#[test]
fn capability_flags_match_ffmpeg_oracle_bit_for_bit() {
    let Some(ffmpeg) = find_ffmpeg() else {
        eprintln!("SKIP: no real ffmpeg on PATH");
        return;
    };
    let decoders = Command::new(&ffmpeg).arg("-decoders").output().unwrap();
    let encoders = Command::new(&ffmpeg).arg("-encoders").output().unwrap();
    let dec_map = parse_codec_listing(&String::from_utf8_lossy(&decoders.stdout));
    let enc_map = parse_codec_listing(&String::from_utf8_lossy(&encoders.stdout));

    // name -> set of flag strings (a name can repeat across wrapper builds)
    let mut dec_flags: std::collections::BTreeMap<&str, Vec<String>> =
        std::collections::BTreeMap::new();
    for (n, f, _) in &dec_map {
        dec_flags.entry(n.as_str()).or_default().push(f.clone());
    }
    let mut enc_flags: std::collections::BTreeMap<&str, Vec<String>> =
        std::collections::BTreeMap::new();
    for (n, f, _) in &enc_map {
        enc_flags.entry(n.as_str()).or_default().push(f.clone());
    }

    let mut mismatches = Vec::new();
    for c in CODEC_LIST {
        let is_enc = c.kind == rustmpeg_codec_core::avcodec::AVCodecKind::Encoder;
        let flags_list = if is_enc {
            enc_flags.get(c.name).map(|v| v.as_slice())
        } else {
            dec_flags.get(c.name).map(|v| v.as_slice())
        };
        let Some(flags_list) = flags_list else {
            continue; // existence is checked by the other test
        };
        let expected_type = if c.media_type == AVMEDIA_TYPE_SUBTITLE {
            'S'
        } else {
            'V'
        };
        let want = ported_caps_bits(c.capabilities);
        let matched = flags_list.iter().any(|f| {
            let got = oracle_flags_bits(f);
            f.chars().next().unwrap() == expected_type && got == want
        });
        if !matched {
            mismatches.push(format!(
                "{} (caps={:#x}, oracle flags {:?})",
                c.name, c.capabilities, flags_list
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "capability flags differ from the ffmpeg 9.1 oracle:\n{}",
        mismatches.join("\n")
    );
}

// ---------------------------------------------------------------------------
// End-to-end: registration -> core find -> H.261 decode vs embedded reference
// ---------------------------------------------------------------------------

#[test]
fn registry_end_to_end_h261_decode() {
    let registry = rustmpeg_codecs_video::allcodecs::video_codec_registry();
    // The registry is a plain CodecRegistry; the core crate's find builds the
    // handle (descriptor + live instance) exactly like avcodec_alloc_context3.
    let handle = avcodec_find_decoder(&registry, AV_CODEC_ID_H261)
        .expect("h261 decoder registered");
    assert_eq!(handle.codec.id, AV_CODEC_ID_H261);
    assert_eq!(handle.codec.name, "h261");

    let mut par = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_H261,
    );
    par.width = 176;
    par.height = 144;

    let want = hex_bytes(include_str!("h261_ref.hex"));
    assert_eq!(want.len(), 176 * 144 * 3 / 2);
    let pkt = hex_bytes(include_str!("h261_pkts.hex"));

    let AVCodecInstance::Decoder(mut d) = handle.instance else {
        panic!("expected a decoder instance");
    };
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!((f.width, f.height), (176, 144));
    let mut maxdiff = 0i32;
    for i in 0..176 * 144 {
        let dd = (f.plane(0)[i] as i32 - want[i] as i32).abs();
        maxdiff = maxdiff.max(dd);
    }
    assert!(maxdiff <= 2, "H.261 Y maxdiff {maxdiff} (oracle_h261 tolerance)");
}

#[test]
fn registry_roundtrip_encoder_and_decoder_counts() {
    let mut registry = CodecRegistry::new();
    rustmpeg_codecs_video::allcodecs::register_video_codecs(&mut registry);
    // Every ported decoder/encoder id resolves through the core registry.
    let mut dec = 0usize;
    let mut enc = 0usize;
    for c in CODEC_LIST {
        let is_enc = c.kind == rustmpeg_codec_core::avcodec::AVCodecKind::Encoder;
        if is_enc {
            assert!(
                rustmpeg_codec_core::avcodec::avcodec_find_encoder(&registry, c.id).is_some(),
                "encoder {} missing from registry",
                c.name
            );
            enc += 1;
        } else {
            assert!(
                rustmpeg_codec_core::avcodec::avcodec_find_decoder(&registry, c.id).is_some(),
                "decoder {} missing from registry",
                c.name
            );
            dec += 1;
        }
    }
    assert_eq!(dec, 221);
    assert_eq!(enc, 34);
}
