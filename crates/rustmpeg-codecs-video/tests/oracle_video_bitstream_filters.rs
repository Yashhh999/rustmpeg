//! Oracle tests for `libavcodec/bitstream_filters.c` — the bitstream-filter
//! registry (`av_bsf_iterate`, `av_bsf_get_by_name`,
//! `ff_bsf_child_class_iterate` and the generated `bsf_list.c` table).
//!
//! The registry is metadata-only, so the oracle is the ffmpeg CLI itself:
//!
//! * `ffmpeg -bsfs` — the registered filter names, in registry order.
//! * `ffmpeg -h bsf=<name>` — the `Supported codecs:` line (the descriptor's
//!   `codec_ids` mapped through `avcodec_get_name`) and the
//!   `<class> AVOptions:` line (the descriptor's `priv_class->class_name`).
//!
//! Two special cases verified against the C sources: `sink` has a private
//! class with a NULL option table (no `AVOptions` section), and `lcevc_merge`'s
//! class has a NULL option table but a `packetsync` child class (the CLI
//! prints `packetsync AVOptions:` for it).
//!
//! Fixtures (`FFMPEG_*_HEX` below) were captured from the system `FFmpeg` 9.1
//! (gyan full build, libavcodec 63.24.100) and are fully embedded: the tests
//! never require ffmpeg to be present. When a real ffmpeg is found on `PATH`
//! (skipping binaries whose `-version` mentions `rustmpeg`) and its banner
//! says 9.1, the live output is compared as well; a different build
//! configuration skips the live comparison with a note.

use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codec_core::codec_desc::avcodec_get_name;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_NONE;
use rustmpeg_codecs_video::bitstream_filters::{
    BITSTREAM_FILTERS, av_bsf_get_by_name, av_bsf_iterate,
};

// Captured from the system FFmpeg 9.1 (gyan full build, libavcodec 63.24.100).
// Fixture 1: raw `ffmpeg -hide_banner -bsfs` stdout.
pub const FFMPEG_BSFS_HEX: &str = "42697473747265616d2066696c746572733a0a6161635f61647473746f6173630a6168785f746f5f6d70320a6170765f6d657461646174610a6176315f6672616d655f6d657267650a6176315f6672616d655f73706c69740a6176315f6d657461646174610a63686f6d700a64756d705f65787472610a6463615f636f72650a646f76695f7270750a646f76695f73706c69740a647473327074730a64765f6572726f725f6d61726b65720a656163335f636f72650a6569613630385f746f5f736d7074653433366d0a6576635f6672616d655f6d657267650a657874726163745f6578747261646174610a66696c7465725f756e6974730a683236345f6d657461646174610a683236345f6d7034746f616e6e6578620a683236345f726564756e64616e745f7070730a68617071615f657874726163740a686576635f6d657461646174610a686576635f6d7034746f616e6e6578620a696d7864756d700a6a7065676170700a6c636576635f6d657267650a6c636576635f6d657461646174610a6d656469613130305f746f5f6d6a706567620a6d6a706567326a7065670a6d6a7065676164756d700a6d706567325f6d657461646174610a6d706567345f756e7061636b5f626672616d65730a6d6f7632746578747375620a6e6f6973650a6e756c6c0a6f7075735f6d657461646174610a70636d5f72656368756e6b0a7067735f6672616d655f6d657267650a70726f7265735f6d657461646174610a72656d6f76655f65787472610a73657474730a736964655f646174610a73686f77696e666f0a736d7074653433366d5f746f5f6569613630380a74657874326d6f767375620a74726163655f686561646572730a7472696d0a7472756568645f636f72650a7670395f6d657461646174610a7670395f7261775f72656f726465720a7670395f73757065726672616d650a7670395f73757065726672616d655f73706c69740a7676635f6d657461646174610a7676635f6d7034746f616e6e6578620a736f757263650a73696e6b0a0a";

// Fixture 2: per-filter `ffmpeg -hide_banner -h bsf=<name>` extraction.
// Format per line: <name>\t<codecs comma-separated or ->\t<AVOptions class or ->
pub const FFMPEG_H_BSF_HEX: &str = "6161635f61647473746f61736309616163092d0a6168785f746f5f6d703209616878092d0a6170765f6d6574616461746109617076096170765f6d657461646174615f6273660a6176315f6672616d655f6d6572676509617631092d0a6176315f6672616d655f73706c697409617631092d0a6176315f6d6574616461746109617631096176315f6d657461646174615f6273660a63686f6d70092d092d0a64756d705f6578747261092d0964756d705f657874726164617461206273660a6463615f636f726509647473092d0a646f76695f72707509686576632c61763109646f76695f7270755f6273660a646f76695f73706c6974096865766309646f76695f73706c69745f6273660a6474733270747309683236342c68657663092d0a64765f6572726f725f6d61726b6572096476766964656f0964765f6572726f725f6d61726b65720a656163335f636f72650965616333092d0a6569613630385f746f5f736d7074653433366d096569615f363038096569613630385f746f5f736d7074653433366d2062697473747265616d2066696c7465720a6576635f6672616d655f6d6572676509657663092d0a657874726163745f657874726164617461096176312c617673322c617673332c636176732c683236342c686576632c6c636576632c6d70656731766964656f2c6d70656732766964656f2c6d706567342c7663312c76766309657874726163745f6578747261646174610a66696c7465725f756e697473096170762c6176312c683236342c686576632c7676632c6c636576632c6d6a7065672c6d70656732766964656f2c7670382c7670390966696c7465725f756e6974730a683236345f6d65746164617461096832363409683236345f6d657461646174615f6273660a683236345f6d7034746f616e6e6578620968323634092d0a683236345f726564756e64616e745f7070730968323634092d0a68617071615f65787472616374096861700968617071615f657874726163745f6273660a686576635f6d65746164617461096865766309683236355f6d657461646174615f6273660a686576635f6d7034746f616e6e6578620968657663092d0a696d7864756d70096d70656732766964656f092d0a6a706567617070096d6a706567096a7065676170700a6c636576635f6d65726765092d097061636b657473796e630a6c636576635f6d65746164617461096c63657663096c636576635f6d657461646174615f6273660a6d656469613130305f746f5f6d6a70656762096d65646961313030092d0a6d6a706567326a706567096d6a706567092d0a6d6a7065676164756d70096d6a706567092d0a6d706567325f6d65746164617461096d70656732766964656f096d706567325f6d657461646174615f6273660a6d706567345f756e7061636b5f626672616d6573096d70656734092d0a6d6f763274657874737562092d092d0a6e6f697365092d096e6f6973650a6e756c6c092d092d0a6f7075735f6d65746164617461096f707573096f7075735f6d657461646174615f6273660a70636d5f72656368756e6b0970636d5f616c61772c70636d5f6631366c652c70636d5f6632346c652c70636d5f66333262652c70636d5f6633326c652c70636d5f66363462652c70636d5f6636346c652c70636d5f6d756c61772c70636d5f73313662652c70636d5f7331366c652c70636d5f73323462652c70636d5f733234646175642c70636d5f7332346c652c70636d5f73333262652c70636d5f7333326c652c70636d5f73363462652c70636d5f7336346c652c70636d5f73382c70636d5f7367612c70636d5f75382c70636d5f766964630970636d5f72656368756e6b5f6273660a7067735f6672616d655f6d657267650968646d765f7067735f7375627469746c65092d0a70726f7265735f6d657461646174610970726f7265730970726f7265735f6d657461646174615f6273660a72656d6f76655f6578747261092d0972656d6f76655f6578747261646174610a7365747473092d0973657474735f6273660a736964655f64617461092d09736964655f64617461206273660a73686f77696e666f092d092d0a736d7074653433366d5f746f5f65696136303809736d7074655f3433366d5f616e63092d0a74657874326d6f76737562092d092d0a74726163655f68656164657273096170762c6176312c683236342c686576632c7676632c6c636576632c6d6a7065672c6d70656732766964656f2c7670382c767039092d0a7472696d092d097472696d0a7472756568645f636f726509747275656864092d0a7670395f6d6574616461746109767039097670395f6d657461646174615f6273660a7670395f7261775f72656f7264657209767039092d0a7670395f73757065726672616d6509767039092d0a7670395f73757065726672616d655f73706c697409767039092d0a7676635f6d657461646174610976766309683236365f6d657461646174615f6273660a7676635f6d7034746f616e6e65786209767663092d0a736f75726365092d096275666665720a73696e6b092d092d0a";

pub const FFMPEG_VERSION_HEX: &str = "66666d7065672076657273696f6e20392e312d66756c6c5f6275696c642d7777772e6779616e2e64657620436f707972696768742028632920323030302d32303236207468652046466d70656720646576656c6f70657273";

fn hex_decode(s: &str) -> Vec<u8> {
    s.as_bytes()
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect()
}

fn hex_string(s: &str) -> String {
    String::from_utf8(hex_decode(s)).unwrap()
}

/// Parsed `ffmpeg -h bsf=<name>` output.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HInfo {
    /// The `Supported codecs:` list (empty when the line is absent).
    codecs: Vec<String>,
    /// The `<class> AVOptions:` class name (None when the section is absent).
    class: Option<String>,
}

/// Oracle data: either the embedded fixture or a live ffmpeg run.
#[derive(Debug, Clone, PartialEq, Eq)]
struct OracleData {
    /// Names from `ffmpeg -bsfs`, in registry order.
    bsfs: Vec<String>,
    /// Per-filter `-h` extraction, in the same order.
    filters: Vec<(String, HInfo)>,
    /// First line of `ffmpeg -version`.
    version: String,
}

fn parse_h_output(text: &str) -> HInfo {
    let mut codecs = None;
    let mut class = None;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("Supported codecs: ") {
            codecs = Some(rest.split_whitespace().map(str::to_string).collect());
        } else if let Some(rest) = trimmed.strip_suffix(" AVOptions:") {
            class = Some(rest.to_string());
        }
    }
    HInfo {
        codecs: codecs.unwrap_or_default(),
        class,
    }
}

fn fixture_oracle() -> OracleData {
    let bsfs_text = hex_string(FFMPEG_BSFS_HEX);
    let bsfs: Vec<String> = bsfs_text
        .lines()
        .skip(1) // "Bitstream filters:"
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect();
    let h_text = hex_string(FFMPEG_H_BSF_HEX);
    let filters: Vec<(String, HInfo)> = h_text
        .lines()
        .map(|line| {
            let mut parts = line.split('\t');
            let name = parts.next().unwrap().to_string();
            let codecs = parts.next().unwrap();
            let class = parts.next().unwrap();
            let info = HInfo {
                codecs: if codecs == "-" {
                    Vec::new()
                } else {
                    codecs.split(',').map(str::to_string).collect()
                },
                class: if class == "-" {
                    None
                } else {
                    Some(class.to_string())
                },
            };
            (name, info)
        })
        .collect();
    OracleData {
        bsfs,
        filters,
        version: hex_string(FFMPEG_VERSION_HEX),
    }
}

/// Walk `PATH` for a real `ffmpeg`, skipping rustmpeg shadow builds.
fn system_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(PathBuf::from(p));
    }
    let exe = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(exe);
        if candidate.components().any(|x| x.as_os_str() == "target") {
            continue;
        }
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let ver = String::from_utf8_lossy(&out.stdout);
            if ver.contains("rustmpeg") {
                continue;
            }
        }
        return Some(candidate);
    }
    None
}

fn live_oracle() -> Option<OracleData> {
    let ffmpeg = system_ffmpeg()?;
    let out = Command::new(&ffmpeg).arg("-version").output().ok()?;
    let version = String::from_utf8_lossy(&out.stdout);
    let first_line = version.lines().next()?.to_string();
    // The registry is release/9.1-specific: only compare against 9.1 builds.
    let ver_token = first_line.split("version ").nth(1)?.split(' ').next()?;
    if !(ver_token == "9.1" || ver_token.starts_with("9.1.") || ver_token.starts_with("9.1-")) {
        eprintln!("live ffmpeg is not 9.1 ({first_line}); skipping live oracle");
        return None;
    }
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-bsfs"])
        .output()
        .ok()?;
    let bsfs_text = String::from_utf8_lossy(&out.stdout);
    let bsfs: Vec<String> = bsfs_text
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect();
    let mut filters = Vec::new();
    for name in &bsfs {
        let out = Command::new(&ffmpeg)
            .args(["-hide_banner", "-h", &format!("bsf={name}")])
            .output()
            .ok()?;
        let info = parse_h_output(&String::from_utf8_lossy(&out.stdout));
        filters.push((name.clone(), info));
    }
    Some(OracleData {
        bsfs,
        filters,
        version: first_line,
    })
}

/// Check the registry against oracle data (fixture or live).
fn check_registry(oracle: &OracleData) {
    // 1. Names + order from `ffmpeg -bsfs`.
    let mut opaque = 0usize;
    let mut names = Vec::new();
    while let Some(f) = av_bsf_iterate(&mut opaque) {
        names.push(f.p.name.to_string());
    }
    assert_eq!(names, oracle.bsfs, "registry order vs ffmpeg -bsfs");
    assert_eq!(BITSTREAM_FILTERS.len(), 57);
    assert_eq!(oracle.filters.len(), names.len());

    for (name, info) in &oracle.filters {
        let f = av_bsf_get_by_name(Some(name))
            .unwrap_or_else(|| panic!("ffmpeg lists {name}, registry does not"));
        // 2. codec_ids (minus the AV_CODEC_ID_NONE terminator) mapped through
        //    avcodec_get_name == the `Supported codecs:` list.
        let ours: Vec<String> =
            f.p.codec_ids
                .unwrap_or(&[])
                .iter()
                .copied()
                .filter(|&id| id != AV_CODEC_ID_NONE)
                .map(avcodec_get_name)
                .map(str::to_string)
                .collect();
        assert_eq!(ours, info.codecs, "{name} codec_ids");
        // 3. priv_class class_name == the AVOptions class (special cases).
        let expected_class = match name.as_str() {
            // sink: priv_class exists but its option table is NULL.
            "sink" => None,
            // lcevc_merge: NULL table but a packetsync child class.
            "lcevc_merge" => Some("packetsync".to_string()),
            _ => f.priv_class.map(|c| c.class_name.to_string()),
        };
        assert_eq!(expected_class, info.class, "{name} priv_class");
    }
}

#[test]
fn registry_matches_embedded_ffmpeg91_fixture() {
    let fixture = fixture_oracle();
    assert_eq!(fixture.bsfs.len(), 57);
    assert_eq!(fixture.filters.len(), 57);
    check_registry(&fixture);
}

#[test]
fn live_ffmpeg91_matches_registry() {
    let Some(live) = live_oracle() else {
        return;
    };
    let fixture = fixture_oracle();
    // A different 9.1 build configuration (disabled filters) is not a port
    // bug: only compare when the live run reproduces the full-build fixture.
    if live.bsfs != fixture.bsfs || live.filters != fixture.filters {
        eprintln!(
            "live ffmpeg ({}) differs from the embedded full-build fixture; \
             skipping live comparison",
            live.version
        );
        return;
    }
    check_registry(&live);
}
