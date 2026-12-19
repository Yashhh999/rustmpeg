//! `libavutil/side_data.c` + `side_data.h` (release/9.1) port: the side-data
//! array helpers used by `AVFrame` and by codec parsers.
//!
//! API mapping vs the C header:
//! * The C functions take `AVFrameSideData ***sd, int *nb_sd`; this crate's
//!   `AVFrame.side_data` is a `Vec<AVFrameSideData>`, so the array and its
//!   length are modelled by `&mut Vec<AVFrameSideData>`. Removal keeps the C
//!   swap-with-the-last-entry behaviour exactly.
//! * [`AVSideDataDescriptor`] is `#[repr(C)]`-equivalent (two fields) and the
//!   `sd_props[]` table is ported entry for entry, gaps included.
//! * Returned `AVFrameSideData *` pointers become `Option<&mut ...>` (or
//!   `Option<&...>` for the lookups).
//! * `ff_frame_side_data_add_from_buf()` (internal in C) is public here
//!   because it is part of side_data.c.
//! * In C an `AVBufferRef` can be NULL; here a side-data entry always owns an
//!   [`AVBuffer`] and [`AVBuffer::new`] is infallible, so the NULL-buffer
//!   paths are not modelled. `av_frame_side_data_add()` with a `None` buffer
//!   therefore returns `None` (it cannot install a NULL buffer into an
//!   existing entry as C's REPLACE path would).
//! * `AVBuffer` is `Arc`-based, so `av_buffer_ref` is a clone and
//!   `av_buffer_unref` is dropping the value.

use crate::error::averror;
use crate::frame::{AVBuffer, AVFrameSideData};
use crate::mem::EINVAL;
use crate::opt::{AVDictionary, av_dict_copy};

/// POSIX `EEXIST` (also the MSVC value): `AVERROR(EEXIST)` is returned by
/// [`av_frame_side_data_clone`] when the type already exists and
/// `AV_FRAME_SIDE_DATA_FLAG_REPLACE` was not set.
pub const EEXIST: i32 = 17;

/// `AV_SIDE_DATA_PROP_GLOBAL`: this side data type should be treated as
/// global metadata.
pub const AV_SIDE_DATA_PROP_GLOBAL: i32 = 1 << 0;
/// `AV_SIDE_DATA_PROP_MULTI`: several instances can meaningfully be present.
pub const AV_SIDE_DATA_PROP_MULTI: i32 = 1 << 1;
/// `AV_SIDE_DATA_PROP_SIZE_DEPENDENT`: the payload depends on the video
/// dimensions.
pub const AV_SIDE_DATA_PROP_SIZE_DEPENDENT: i32 = 1 << 2;
/// `AV_SIDE_DATA_PROP_COLOR_DEPENDENT`: the payload depends on the color
/// space.
pub const AV_SIDE_DATA_PROP_COLOR_DEPENDENT: i32 = 1 << 3;
/// `AV_SIDE_DATA_PROP_CHANNEL_DEPENDENT`: the payload depends on the channel
/// layout.
pub const AV_SIDE_DATA_PROP_CHANNEL_DEPENDENT: i32 = 1 << 4;

/// `AV_FRAME_SIDE_DATA_FLAG_UNIQUE`: remove existing entries of the type
/// before adding.
pub const AV_FRAME_SIDE_DATA_FLAG_UNIQUE: u32 = 1 << 0;
/// `AV_FRAME_SIDE_DATA_FLAG_REPLACE`: replace an existing entry instead of
/// failing.
pub const AV_FRAME_SIDE_DATA_FLAG_REPLACE: u32 = 1 << 1;
/// `AV_FRAME_SIDE_DATA_FLAG_NEW_REF`: add a new reference instead of taking
/// ownership of the caller's buffer.
pub const AV_FRAME_SIDE_DATA_FLAG_NEW_REF: u32 = 1 << 2;

/// `AVSideDataDescriptor` (frame.h): human-readable name plus properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AVSideDataDescriptor {
    /// Human-readable side data description.
    pub name: &'static str,
    /// Bit set of `AV_SIDE_DATA_PROP_*`.
    pub props: i32,
}

const fn desc(name: &'static str, props: i32) -> AVSideDataDescriptor {
    AVSideDataDescriptor { name, props }
}

/// `sd_props[]` (side_data.c), indexed by `AVFrameSideDataType`. The C array
/// is a designated-initializer table, so unlisted types are `None`.
static SD_PROPS: [Option<AVSideDataDescriptor>; 39] = [
    Some(desc("AVPanScan", AV_SIDE_DATA_PROP_SIZE_DEPENDENT)),
    Some(desc("ATSC A53 Part 4 Closed Captions", 0)),
    Some(desc("Stereo 3D", AV_SIDE_DATA_PROP_GLOBAL)),
    Some(desc(
        "AVMatrixEncoding",
        AV_SIDE_DATA_PROP_CHANNEL_DEPENDENT,
    )),
    Some(desc(
        "Metadata relevant to a downmix procedure",
        AV_SIDE_DATA_PROP_CHANNEL_DEPENDENT,
    )),
    Some(desc("AVReplayGain", AV_SIDE_DATA_PROP_GLOBAL)),
    Some(desc("3x3 displaymatrix", AV_SIDE_DATA_PROP_GLOBAL)),
    Some(desc("Active format description", 0)),
    Some(desc("Motion vectors", AV_SIDE_DATA_PROP_SIZE_DEPENDENT)),
    Some(desc("Skip samples", 0)),
    Some(desc("Audio service type", AV_SIDE_DATA_PROP_GLOBAL)),
    Some(desc(
        "Mastering display metadata",
        AV_SIDE_DATA_PROP_GLOBAL | AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc("GOP timecode", 0)),
    Some(desc(
        "Spherical Mapping",
        AV_SIDE_DATA_PROP_GLOBAL | AV_SIDE_DATA_PROP_SIZE_DEPENDENT,
    )),
    Some(desc(
        "Content light level metadata",
        AV_SIDE_DATA_PROP_GLOBAL | AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc(
        "ICC profile",
        AV_SIDE_DATA_PROP_GLOBAL | AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc("SMPTE 12-1 timecode", 0)),
    Some(desc(
        "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)",
        AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc(
        "Regions Of Interest",
        AV_SIDE_DATA_PROP_SIZE_DEPENDENT,
    )),
    Some(desc("Video encoding parameters", 0)),
    Some(desc(
        "H.26[45] User Data Unregistered SEI message",
        AV_SIDE_DATA_PROP_MULTI,
    )),
    Some(desc("Film grain parameters", 0)),
    Some(desc(
        "Bounding boxes for object detection and classification",
        AV_SIDE_DATA_PROP_SIZE_DEPENDENT,
    )),
    Some(desc(
        "Dolby Vision RPU Data",
        AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc(
        "Dolby Vision Metadata",
        AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc(
        "HDR Dynamic Metadata CUVA 005.1 2021 (Vivid)",
        AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc(
        "Ambient viewing environment",
        AV_SIDE_DATA_PROP_GLOBAL,
    )),
    Some(desc(
        "Encoding video hint",
        AV_SIDE_DATA_PROP_SIZE_DEPENDENT,
    )),
    Some(desc("LCEVC NAL data", AV_SIDE_DATA_PROP_SIZE_DEPENDENT)),
    Some(desc("View ID", 0)),
    Some(desc(
        "3D Reference Displays Information",
        AV_SIDE_DATA_PROP_GLOBAL,
    )),
    Some(desc("EXIF metadata", AV_SIDE_DATA_PROP_GLOBAL)),
    Some(desc(
        "HDR Dynamic Metadata SMPTE2094-50",
        AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc("IAMF Mix Gain Parameter Data", 0)),
    Some(desc(
        "IAMF Demixing Info Parameter Data",
        AV_SIDE_DATA_PROP_CHANNEL_DEPENDENT,
    )),
    Some(desc("IAMF Recon Gain Info Parameter Data", 0)),
    Some(desc(
        "RAW camera color parameters",
        AV_SIDE_DATA_PROP_GLOBAL | AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
    Some(desc("Downmix Matrix", AV_SIDE_DATA_PROP_CHANNEL_DEPENDENT)),
    Some(desc(
        "Gain map parameters",
        AV_SIDE_DATA_PROP_GLOBAL | AV_SIDE_DATA_PROP_COLOR_DEPENDENT,
    )),
];

/// `av_frame_side_data_desc()`: descriptor for a side-data type, or `None`
/// for an invalid/unmapped type.
#[must_use]
pub fn av_frame_side_data_desc(type_: i32) -> Option<&'static AVSideDataDescriptor> {
    // C: unsigned t = type; if (t < FF_ARRAY_ELEMS(sd_props) && sd_props[t].name)
    let t = type_ as u32 as usize;
    SD_PROPS.get(t).and_then(Option::as_ref)
}

/// `av_frame_side_data_name()`: human-readable name, or `None`.
#[must_use]
pub fn av_frame_side_data_name(type_: i32) -> Option<&'static str> {
    av_frame_side_data_desc(type_).map(|d| d.name)
}

/// `av_frame_side_data_remove()`: remove every entry of `type`. The C loop
/// walks backwards and moves the last entry into the freed slot; the port
/// does the same with `Vec::swap_remove`.
pub fn av_frame_side_data_remove(sd: &mut Vec<AVFrameSideData>, type_: i32) {
    let mut i = sd.len();
    while i > 0 {
        i -= 1;
        if sd[i].type_ == type_ {
            sd.swap_remove(i);
        }
    }
}

/// `av_frame_side_data_remove_by_props()`: remove entries whose descriptor
/// shares at least one bit with `props`.
pub fn av_frame_side_data_remove_by_props(sd: &mut Vec<AVFrameSideData>, props: i32) {
    let mut i = sd.len();
    while i > 0 {
        i -= 1;
        let Some(desc) = av_frame_side_data_desc(sd[i].type_) else {
            continue;
        };
        if desc.props & props == 0 {
            continue;
        }
        sd.swap_remove(i);
    }
}

/// `av_frame_side_data_free()`: drop all entries (C also frees the array).
pub fn av_frame_side_data_free(sd: &mut Vec<AVFrameSideData>) {
    sd.clear();
}

/// `ff_frame_side_data_add_from_buf()`: append one entry owning `buf`.
pub fn ff_frame_side_data_add_from_buf(
    sd: &mut Vec<AVFrameSideData>,
    type_: i32,
    buf: AVBuffer,
) -> Option<&mut AVFrameSideData> {
    // C: (unsigned)*nb_sd >= FFMIN(INT_MAX, SIZE_MAX) -> NULL.
    if sd.len() >= i32::MAX as usize {
        return None;
    }
    sd.push(AVFrameSideData {
        type_,
        buf,
        metadata: None,
    });
    sd.last_mut()
}

/// `av_frame_side_data_new()`: allocate a `size`-byte entry of `type`, with
/// the `AV_FRAME_SIDE_DATA_FLAG_*` behaviour.
pub fn av_frame_side_data_new(
    sd: &mut Vec<AVFrameSideData>,
    type_: i32,
    size: usize,
    flags: u32,
) -> Option<&mut AVFrameSideData> {
    let desc = av_frame_side_data_desc(type_);
    let buf = AVBuffer::new(size);

    if flags & AV_FRAME_SIDE_DATA_FLAG_UNIQUE != 0 {
        av_frame_side_data_remove(sd, type_);
    }
    if desc.is_none_or(|d| d.props & AV_SIDE_DATA_PROP_MULTI == 0) {
        if let Some(idx) = sd.iter().position(|e| e.type_ == type_) {
            if flags & AV_FRAME_SIDE_DATA_FLAG_REPLACE == 0 {
                return None;
            }
            // replace_side_data_from_buf(): metadata is dropped, buffer
            // swapped in.
            sd[idx].metadata = None;
            sd[idx].buf = buf;
            return Some(&mut sd[idx]);
        }
    }
    ff_frame_side_data_add_from_buf(sd, type_, buf)
}

/// `av_frame_side_data_add()`: add `buf` to the array, transferring
/// ownership (setting it to `None`) unless
/// `AV_FRAME_SIDE_DATA_FLAG_NEW_REF` is set.
pub fn av_frame_side_data_add<'a>(
    sd: &'a mut Vec<AVFrameSideData>,
    type_: i32,
    buf: &mut Option<AVBuffer>,
    flags: u32,
) -> Option<&'a mut AVFrameSideData> {
    let desc = av_frame_side_data_desc(type_);
    let new_ref = flags & AV_FRAME_SIDE_DATA_FLAG_NEW_REF != 0;
    // C aliases *pbuf; NEW_REF takes an extra reference instead. Ownership is
    // only cleared below, on the paths where C does `*pbuf = NULL`.
    let owned = buf.clone()?;

    if flags & AV_FRAME_SIDE_DATA_FLAG_UNIQUE != 0 {
        av_frame_side_data_remove(sd, type_);
    }
    if desc.is_none_or(|d| d.props & AV_SIDE_DATA_PROP_MULTI == 0) {
        if let Some(idx) = sd.iter().position(|e| e.type_ == type_) {
            if flags & AV_FRAME_SIDE_DATA_FLAG_REPLACE == 0 {
                return None;
            }
            sd[idx].metadata = None;
            sd[idx].buf = owned;
            if !new_ref {
                *buf = None;
            }
            return Some(&mut sd[idx]);
        }
    }
    let ret = ff_frame_side_data_add_from_buf(sd, type_, owned)?;
    if !new_ref {
        *buf = None;
    }
    Some(ret)
}

/// `av_frame_side_data_clone()`: copy `src` into the array; returns 0, a
/// negative AVERROR, or `AVERROR(EEXIST)` for a duplicate without
/// `AV_FRAME_SIDE_DATA_FLAG_REPLACE`.
pub fn av_frame_side_data_clone(
    sd: &mut Vec<AVFrameSideData>,
    src: Option<&AVFrameSideData>,
    flags: u32,
) -> i32 {
    let Some(src) = src else {
        return averror(EINVAL);
    };
    let desc = av_frame_side_data_desc(src.type_);

    if flags & AV_FRAME_SIDE_DATA_FLAG_UNIQUE != 0 {
        av_frame_side_data_remove(sd, src.type_);
    }
    if desc.is_none_or(|d| d.props & AV_SIDE_DATA_PROP_MULTI == 0) {
        if let Some(idx) = sd.iter().position(|e| e.type_ == src.type_) {
            if flags & AV_FRAME_SIDE_DATA_FLAG_REPLACE == 0 {
                return averror(EEXIST);
            }
            let mut dict: Option<AVDictionary> = None;
            let ret = av_dict_copy(&mut dict, src.metadata.as_ref(), 0);
            if ret < 0 {
                return ret;
            }
            sd[idx].buf = src.buf.clone();
            sd[idx].metadata = dict;
            return 0;
        }
    }

    let mut dict: Option<AVDictionary> = None;
    let ret = av_dict_copy(&mut dict, src.metadata.as_ref(), 0);
    if ret < 0 {
        return ret;
    }
    sd.push(AVFrameSideData {
        type_: src.type_,
        buf: src.buf.clone(),
        metadata: dict,
    });
    0
}

/// `av_frame_side_data_get_c()`: first entry of `type`.
#[must_use]
pub fn av_frame_side_data_get(sd: &[AVFrameSideData], type_: i32) -> Option<&AVFrameSideData> {
    sd.iter().find(|e| e.type_ == type_)
}

/// Alias for the C `av_frame_side_data_get_c()` name.
#[must_use]
pub fn av_frame_side_data_get_c(sd: &[AVFrameSideData], type_: i32) -> Option<&AVFrameSideData> {
    av_frame_side_data_get(sd, type_)
}
