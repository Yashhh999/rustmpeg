//! Matroska tags: the `Tags`/`Tag`/`SimpleTag`/`Targets` EBML model and the
//! metadata conversion of `matroskadec.c` (`matroska_convert_tag`,
//! `matroska_convert_tags`), plus the shared dictionary helpers used by the
//! muxer half (`mkv_write_simpletag`/`mkv_write_tag`/`mkv_write_tags`, which
//! lives in [`crate::mux`] because it shares the muxer's EBML writer).
//!
//! Demux model (matroskadec.c):
//! - every `Tag` element carries a `Targets` (attachment UID, chapter UID,
//!   track UID and/or a type string) and a list of nested `SimpleTag`s;
//! - a `SimpleTag` has `TagName`, `TagString`, `TagLanguage` (default
//!   `und`), `TagDefault` (the spec-buggy `0x44B4` alias included) and
//!   nested `SimpleTag`s;
//! - chapter/track targets are matched against the parsed chapter/track
//!   UIDs and land in the corresponding `AVChapter`/`AVStream` metadata;
//!   attachment targets are matched against the attachment streams
//!   ([`crate::attachments`]);
//! - every converted dictionary then runs `ff_mkv_metadata_conv`
//!   (native Matroska names -> generic names, `metadata.c`).

use rustmpeg_util::opt::{
    AV_DICT_DEDUP, AV_DICT_MULTIKEY, AVDictionary, av_dict_set, av_strcasecmp,
};

// ---------------------------------------------------------------- element ids
// (libavformat/matroska.h)

/// `MATROSKA_ID_TAGS`.
pub const ID_TAGS: u32 = 0x1254_C367;
/// `MATROSKA_ID_TAG`.
pub const ID_TAG: u32 = 0x7373;
/// `MATROSKA_ID_SIMPLETAG`.
pub const ID_SIMPLETAG: u32 = 0x67C8;
/// `MATROSKA_ID_TAGNAME`.
pub const ID_TAGNAME: u32 = 0x45A3;
/// `MATROSKA_ID_TAGSTRING`.
pub const ID_TAGSTRING: u32 = 0x4487;
/// `MATROSKA_ID_TAGLANG`.
pub const ID_TAGLANG: u32 = 0x447A;
/// `MATROSKA_ID_TAGDEFAULT`.
pub const ID_TAGDEFAULT: u32 = 0x4484;
/// `MATROSKA_ID_TAGDEFAULT_BUG`.
pub const ID_TAGDEFAULT_BUG: u32 = 0x44B4;
/// `MATROSKA_ID_TAGTARGETS`.
pub const ID_TAGTARGETS: u32 = 0x63C0;
/// `MATROSKA_ID_TAGTARGETS_TYPE`.
pub const ID_TAGTARGETS_TYPE: u32 = 0x63CA;
/// `MATROSKA_ID_TAGTARGETS_TYPEVALUE`.
pub const ID_TAGTARGETS_TYPEVALUE: u32 = 0x68CA;
/// `MATROSKA_ID_TAGTARGETS_TRACKUID`.
pub const ID_TAGTARGETS_TRACKUID: u32 = 0x63C5;
/// `MATROSKA_ID_TAGTARGETS_CHAPTERUID`.
pub const ID_TAGTARGETS_CHAPTERUID: u32 = 0x63C4;
/// `MATROSKA_ID_TAGTARGETS_ATTACHUID`.
pub const ID_TAGTARGETS_ATTACHUID: u32 = 0x63C6;

/// One `MatroskaTag` (a `SimpleTag`). `lang` starts as `"und"`
/// (`ebml_parse_nest` applies the syntax default), `name`/`string` are the
/// optional EBML strings and `sub` the nested `SimpleTag` list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatroskaTag {
    pub name: Option<String>,
    pub string: Option<String>,
    pub lang: String,
    pub def: u64,
    pub sub: Vec<MatroskaTag>,
}

impl Default for MatroskaTag {
    fn default() -> Self {
        Self {
            name: None,
            string: None,
            lang: "und".to_string(),
            def: 0,
            sub: Vec::new(),
        }
    }
}

/// `MatroskaTagTarget`: `typevalue` defaults to 50, the UIDs to 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatroskaTagTarget {
    pub type_: Option<String>,
    pub typevalue: u64,
    pub trackuid: u64,
    pub chapteruid: u64,
    pub attachuid: u64,
}

impl Default for MatroskaTagTarget {
    fn default() -> Self {
        Self {
            type_: None,
            typevalue: 50,
            trackuid: 0,
            chapteruid: 0,
            attachuid: 0,
        }
    }
}

/// `MatroskaTags`: one `Tag` element (targets + simple tag list).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MatroskaTags {
    pub target: MatroskaTagTarget,
    pub tag: Vec<MatroskaTag>,
}

// ------------------------------------------------- metadata ("AVDictionary")
// AVFormatContext.metadata is an AVDictionary; AVStream/AVChapter metadata
// use this crate's Vec<(String, String)> stand-in. Both are driven through
// the same av_dict_set() semantics by round-tripping the Vec through
// rustmpeg-util's literal AVDictionary port.

/// `ff_mkv_metadata_conv` (libavformat/matroska.c): native -> generic.
pub const MKV_METADATA_CONV: &[(&str, &str)] =
    &[("LEAD_PERFORMER", "performer"), ("PART_NUMBER", "track")];

/// A metadata conversion table (`AVMetadataConv[]` as (native, generic)).
pub type MetadataConv = &'static [(&'static str, &'static str)];

fn dict_from_list(list: &[(String, String)]) -> Option<AVDictionary> {
    let mut d: Option<AVDictionary> = None;
    for (k, v) in list {
        av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    d
}

fn list_from_dict(d: &Option<AVDictionary>) -> Vec<(String, String)> {
    match d {
        Some(d) => d
            .entries()
            .iter()
            .filter_map(|e| e.value.as_ref().map(|v| (e.key.clone(), v.clone())))
            .collect(),
        None => Vec::new(),
    }
}

/// `av_dict_set(pm, key, value, 0)` on the `Vec` metadata stand-in
/// (overwrite keeps the C entry shuffling: the matched entry is replaced by
/// the last one and the new value is appended).
pub fn list_set(meta: &mut Vec<(String, String)>, key: &str, value: Option<&str>) {
    let mut d = dict_from_list(meta);
    av_dict_set(&mut d, Some(key), value, 0);
    *meta = list_from_dict(&d);
}

/// `ff_metadata_conv()` (libavformat/metadata.c): rebuild the dictionary,
/// mapping keys through `s_conv` (native -> generic) and then `d_conv`
/// (generic -> native), inserting with `AV_DICT_MULTIKEY | AV_DICT_DEDUP`.
pub fn metadata_conv(
    pm: &mut Option<AVDictionary>,
    d_conv: Option<MetadataConv>,
    s_conv: Option<MetadataConv>,
) {
    if d_conv == s_conv {
        return;
    }
    let Some(old) = pm.take() else { return };
    let mut dst: Option<AVDictionary> = None;
    for e in old.entries() {
        let mut key: &str = &e.key;
        if let Some(sc) = s_conv {
            for (native, generic) in sc {
                if av_strcasecmp(key, native) == 0 {
                    key = generic;
                    break;
                }
            }
        }
        if let Some(dc) = d_conv {
            for (native, generic) in dc {
                if av_strcasecmp(key, generic) == 0 {
                    key = native;
                    break;
                }
            }
        }
        av_dict_set(
            &mut dst,
            Some(key),
            e.value.as_deref(),
            AV_DICT_MULTIKEY | AV_DICT_DEDUP,
        );
    }
    *pm = dst;
}

/// `ff_metadata_conv()` on the `Vec` metadata stand-in.
pub fn list_metadata_conv(
    meta: &mut Vec<(String, String)>,
    d_conv: Option<MetadataConv>,
    s_conv: Option<MetadataConv>,
) {
    let mut d = dict_from_list(meta);
    metadata_conv(&mut d, d_conv, s_conv);
    *meta = list_from_dict(&d);
}

/// Either metadata representation, so [`convert_tag`] has one code path.
pub enum Metadata<'a> {
    /// `AVFormatContext.metadata`.
    Dict(&'a mut Option<AVDictionary>),
    /// `AVStream`/`AVChapter` metadata.
    List(&'a mut Vec<(String, String)>),
}

impl Metadata<'_> {
    /// `av_dict_set(metadata, key, value, 0)`.
    pub fn set(&mut self, key: &str, value: Option<&str>) {
        match self {
            Self::Dict(d) => {
                av_dict_set(d, Some(key), value, 0);
            }
            Self::List(l) => list_set(l, key, value),
        }
    }

    /// `ff_metadata_conv(metadata, NULL, ff_mkv_metadata_conv)`.
    pub fn convert_mkv_to_generic(&mut self) {
        match self {
            Self::Dict(d) => metadata_conv(d, None, Some(MKV_METADATA_CONV)),
            Self::List(l) => list_metadata_conv(l, None, Some(MKV_METADATA_CONV)),
        }
    }
}

/// `matroska_convert_tag()`: recursively export a `SimpleTag` list.
///
/// A tag whose `TagDefault` is set (or that has no language) exports the
/// plain key; a tag with a language other than `und` also exports
/// `key-lang`. `TagString` may be absent, in which case the key is
/// *removed* from the metadata. Nested `SimpleTag`s are prefixed with the
/// parent key. The Matroska -> generic name conversion runs at the end of
/// every recursion level, exactly like upstream.
pub fn convert_tag(list: &[MatroskaTag], metadata: &mut Metadata, prefix: Option<&str>) {
    for tag in list {
        let lang = if tag.lang != "und" {
            Some(tag.lang.as_str())
        } else {
            None
        };
        let Some(name) = tag.name.as_deref() else {
            // "Skipping invalid tag with no TagName."
            continue;
        };
        let key = match prefix {
            Some(prefix) => format!("{prefix}/{name}"),
            None => name.to_string(),
        };
        if tag.def != 0 || lang.is_none() {
            metadata.set(&key, tag.string.as_deref());
            if !tag.sub.is_empty() {
                convert_tag(&tag.sub, metadata, Some(&key));
            }
        }
        if let Some(lang) = lang {
            let key = format!("{key}-{lang}");
            metadata.set(&key, tag.string.as_deref());
            if !tag.sub.is_empty() {
                convert_tag(&tag.sub, metadata, Some(&key));
            }
        }
    }
    metadata.convert_mkv_to_generic();
}

// ------------------------------------------------------------- timestamps
// ff_dict_set_timestamp() (libavformat/utils.c) needs gmtime_r(); there is
// no date type in the crate, so the proleptic Gregorian conversion is
// implemented here (Howard Hinnant's civil_from_days).

/// Days since 1970-01-01 -> (year, month, day), proleptic Gregorian.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// `ff_dict_set_timestamp()`: ISO-8601 UTC `%Y-%m-%dT%H:%M:%S.%06dZ`.
pub fn dict_set_timestamp(metadata: &mut Option<AVDictionary>, key: &str, timestamp: i64) -> i32 {
    let microsecs = timestamp % 1_000_000;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let frac = microsecs + i64::from(microsecs < 0) * 1_000_000;
    let days = seconds.div_euclid(86_400);
    let rem = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let buf = format!(
        "{}-{:02}-{:02}T{:02}:{:02}:{:02}.{frac:06}Z",
        year,
        month,
        day,
        rem / 3600,
        (rem / 60) % 60,
        rem % 60,
    );
    av_dict_set(metadata, Some(key), Some(&buf), 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(
        name: &str,
        value: Option<&str>,
        lang: &str,
        def: u64,
        sub: Vec<MatroskaTag>,
    ) -> MatroskaTag {
        MatroskaTag {
            name: Some(name.to_string()),
            string: value.map(str::to_string),
            lang: lang.to_string(),
            def,
            sub,
        }
    }

    #[test]
    fn convert_tag_plain_and_prefixed() {
        let mut meta: Vec<(String, String)> = Vec::new();
        let mut md = Metadata::List(&mut meta);
        let list = vec![tag("COMMENT", Some("hello"), "und", 0, Vec::new())];
        convert_tag(&list, &mut md, None);
        assert_eq!(meta, vec![("COMMENT".to_string(), "hello".to_string())]);
    }

    #[test]
    fn convert_tag_language_variants() {
        // def=0, lang=eng: only the -eng key.
        let mut meta: Vec<(String, String)> = Vec::new();
        let mut md = Metadata::List(&mut meta);
        convert_tag(
            &[tag("COMMENT", Some("en"), "eng", 0, Vec::new())],
            &mut md,
            None,
        );
        assert_eq!(meta, vec![("COMMENT-eng".to_string(), "en".to_string())]);
        // def=1: both keys.
        let mut meta: Vec<(String, String)> = Vec::new();
        let mut md = Metadata::List(&mut meta);
        convert_tag(
            &[tag("COMMENT", Some("both"), "eng", 1, Vec::new())],
            &mut md,
            None,
        );
        assert_eq!(
            meta,
            vec![
                ("COMMENT".to_string(), "both".to_string()),
                ("COMMENT-eng".to_string(), "both".to_string())
            ]
        );
    }

    #[test]
    fn convert_tag_missing_string_removes() {
        let mut meta: Vec<(String, String)> = vec![("COMMENT".to_string(), "old".to_string())];
        let mut md = Metadata::List(&mut meta);
        convert_tag(&[tag("COMMENT", None, "und", 0, Vec::new())], &mut md, None);
        assert!(meta.is_empty());
    }

    #[test]
    fn convert_tag_nested_prefix_and_conv() {
        let sub = vec![tag("PART_NUMBER", Some("2"), "und", 0, Vec::new())];
        let list = vec![tag("LEAD_PERFORMER", Some("band"), "und", 0, sub)];
        let mut meta: Vec<(String, String)> = Vec::new();
        let mut md = Metadata::List(&mut meta);
        convert_tag(&list, &mut md, None);
        // The nested key keeps the Matroska name (the whole key is not equal
        // to a conversion table entry); only the top-level one is converted.
        assert_eq!(
            meta,
            vec![
                ("performer".to_string(), "band".to_string()),
                ("LEAD_PERFORMER/PART_NUMBER".to_string(), "2".to_string())
            ]
        );
    }

    #[test]
    fn metadata_conv_rebuilds_with_dedup() {
        let mut d: Option<AVDictionary> = None;
        av_dict_set(&mut d, Some("performer"), Some("a"), 0);
        av_dict_set(&mut d, Some("performer"), Some("a"), 0);
        av_dict_set(&mut d, Some("x"), Some("y"), 0);
        metadata_conv(&mut d, Some(MKV_METADATA_CONV), None);
        let l = list_from_dict(&d);
        assert_eq!(
            l,
            vec![
                ("LEAD_PERFORMER".to_string(), "a".to_string()),
                ("x".to_string(), "y".to_string())
            ]
        );
    }

    #[test]
    fn timestamp_is_iso8601() {
        let mut d: Option<AVDictionary> = None;
        // 2024-01-02T03:04:05Z in microseconds since the epoch.
        let ts = 1_704_164_645_000_000i64;
        assert_eq!(dict_set_timestamp(&mut d, "creation_time", ts), 0);
        let l = list_from_dict(&d);
        assert_eq!(
            l,
            vec![(
                "creation_time".to_string(),
                "2024-01-02T03:04:05.000000Z".to_string()
            )]
        );
        // negative timestamp: gmtime_r path with borrow correction
        let mut d: Option<AVDictionary> = None;
        dict_set_timestamp(&mut d, "t", -1);
        assert_eq!(list_from_dict(&d)[0].1, "1969-12-31T23:59:59.999999Z");
    }

    #[test]
    fn matroska_target_defaults() {
        let t = MatroskaTagTarget::default();
        assert_eq!(t.typevalue, 50);
        assert_eq!((t.trackuid, t.chapteruid, t.attachuid), (0, 0, 0));
        let s = MatroskaTag::default();
        assert_eq!(s.lang, "und");
        assert_eq!(s.def, 0);
    }
}
