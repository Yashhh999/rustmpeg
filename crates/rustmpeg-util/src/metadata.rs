//! Bridge between [`AVDictionary`] (`libavutil/dict.c`) and the port-wide
//! `Vec<(String, String)>` metadata model (`AVFormatContext`, `AVStream`,
//! `AVProgram`, `AVChapter` and the CLI).
//!
//! The C metadata type is `AVDictionary *`, so the conversions reproduce the
//! exact `av_dict_*` semantics used by FFmpeg's own metadata helpers:
//!
//! * [`av_dict_from_metadata`] is the pattern of `metadata_to_dict()` in
//!   `fftools/ffmpeg_mux_init.c`: every `(key, value)` pair is inserted with
//!   `av_dict_set(dict, key, value, 0)`. That means keys match
//!   case-insensitively, overwriting an existing key stores the new spelling
//!   and moves the entry to the end of the array (swap-with-last then append),
//!   and the result is `None` for an empty metadata list (C's `NULL`).
//! * [`av_dict_to_metadata`] is `dict_to_metadata()`: it keeps the entries in
//!   dictionary order and drops entries whose `value` is `NULL` (`None`).
//! * [`av_dict_metadata_get`] is `av_dict_get(metadata, key, NULL,
//!   AV_DICT_MATCH_CASE not set)`: ASCII case-insensitive exact-key search,
//!   first entry wins (the helper duplicated in `rustmpeg-format-core` and
//!   `rustmpeg-cli`).
//!
//! [`AVDictionary`] is the literal `libavutil/dict.c` port in
//! [`crate::opt`]; this module adds no new dictionary behavior.

use crate::opt::{AVDictionary, av_dict_get, av_dict_set};

/// The port-wide metadata vector (`Vec<(String, String)>`).
pub type Metadata = Vec<(String, String)>;

/// Convert a metadata vector into an `AVDictionary` with
/// `av_dict_set(..., flags = 0)`, exactly like `metadata_to_dict()` in
/// `fftools/ffmpeg_mux_init.c`.
///
/// Returns `None` for an empty input (C's `NULL` dictionary).
#[must_use]
pub fn av_dict_from_metadata(metadata: &[(String, String)]) -> Option<AVDictionary> {
    av_dict_from_metadata_with_flags(metadata, 0)
}

/// Convert a metadata vector into an `AVDictionary`, passing `flags` to every
/// `av_dict_set()` call (e.g. `AV_DICT_MULTIKEY | AV_DICT_DEDUP`, the flags
/// used by `ff_metadata_conv()` in `libavformat/metadata.c`).
#[must_use]
pub fn av_dict_from_metadata_with_flags(
    metadata: &[(String, String)],
    flags: i32,
) -> Option<AVDictionary> {
    let mut dict: Option<AVDictionary> = None;
    for (key, value) in metadata {
        av_dict_set(&mut dict, Some(key), Some(value), flags);
    }
    dict
}

/// Convert an `AVDictionary` into the port-wide metadata vector, exactly like
/// `dict_to_metadata()` in `fftools/ffmpeg_mux_init.c`: entries stay in
/// dictionary order and `NULL` values (`None`) are skipped.
#[must_use]
pub fn av_dict_to_metadata(dict: Option<&AVDictionary>) -> Metadata {
    dict.map_or_else(Vec::new, |dict| {
        dict.entries()
            .iter()
            .filter_map(|e| e.value.as_ref().map(|v| (e.key.clone(), v.clone())))
            .collect()
    })
}

/// `av_dict_get(metadata, key, NULL, 0)` over a metadata vector:
/// ASCII case-insensitive exact key match, first entry wins.
#[must_use]
pub fn av_dict_metadata_get<'a>(metadata: &'a [(String, String)], key: &str) -> Option<&'a str> {
    metadata
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

impl AVDictionary {
    /// See [`av_dict_from_metadata`].
    #[must_use]
    pub fn from_metadata(metadata: &[(String, String)]) -> Option<Self> {
        av_dict_from_metadata(metadata)
    }

    /// See [`av_dict_to_metadata`].
    #[must_use]
    pub fn to_metadata(&self) -> Metadata {
        av_dict_to_metadata(Some(self))
    }

    /// `av_dict_get(self, key, NULL, 0)` returning the value string.
    #[must_use]
    pub fn get_value(&self, key: &str) -> Option<&str> {
        av_dict_get(Some(self), key, None, 0).and_then(|e| e.value.as_deref())
    }
}
