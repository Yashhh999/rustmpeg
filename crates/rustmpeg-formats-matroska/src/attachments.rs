//! Matroska attachments: the `Attachments`/`AttachedFile` EBML model of
//! `matroskadec.c` (`matroska_attachment`/`matroska_attachments`) with the
//! stream materialization of `matroska_read_header()`, plus the muxer half
//! of `matroskaenc.c` (`mkv_write_attachments`, `get_mimetype`).
//!
//! Demux (matroskadec.c):
//! - every `AttachedFile` carries `FileUID`, `FileName`, `FileMimeType`,
//!   `FileData` and `FileDescription`;
//! - incomplete attachments (missing filename/mime/data) are dropped with an
//!   error message;
//! - a complete attachment becomes a new `AVStream` with `filename`/
//!   `mimetype`/`title` metadata. Image mime types map to a codec id and the
//!   stream is an attached picture (`AV_DISPOSITION_ATTACHED_PIC`,
//!   `AVMEDIA_TYPE_VIDEO`, the image bytes in `attached_pic`); every other
//!   mime type becomes `AVMEDIA_TYPE_ATTACHMENT` with the bytes as
//!   extradata and the codec id from [`MKV_MIME_TAGS`];
//! - attachment-targeted tags land in that stream's metadata
//!   (`matroska_convert_tags`).
//!
//! Mux (matroskaenc.c):
//! - `AVMEDIA_TYPE_ATTACHMENT` streams are not Tracks; they are written as
//!   `AttachedFile` elements (description from `title`, `FileName`,
//!   `FileMimeType`, `FileData` from extradata, `FileUID` = TrackUID);
//! - `mimetype` metadata wins, then the codec descriptor's first mime type,
//!   then `text/plain` for `AV_CODEC_ID_TEXT`.

use rustmpeg_codec_core::codec_desc::avcodec_descriptor_get;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::context::{AVStream, disposition};
use rustmpeg_util::{AVPacket, av_strstart, pkt_flag};

// ---------------------------------------------------------------- element ids
// (libavformat/matroska.h)

/// `MATROSKA_ID_FILEUID`.
pub const ID_FILEUID: u32 = 0x46AE;
/// `MATROSKA_ID_FILENAME`.
pub const ID_FILENAME: u32 = 0x466E;
/// `MATROSKA_ID_FILEMIMETYPE`.
pub const ID_FILEMIMETYPE: u32 = 0x4660;
/// `MATROSKA_ID_FILEDATA`.
pub const ID_FILEDATA: u32 = 0x465C;
/// `MATROSKA_ID_FILEDESC`.
pub const ID_FILEDESC: u32 = 0x467E;
/// `MATROSKA_ID_ATTACHEDFILE`.
pub const ID_ATTACHEDFILE: u32 = 0x61A7;

/// One `MatroskaAttachment` (`MatroskaAttachment` in matroskadec.c).
/// `bin` is the `FileData` payload (an `EbmlBin` upstream).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MatroskaAttachment {
    pub uid: u64,
    pub filename: Option<String>,
    pub description: Option<String>,
    pub mime: Option<String>,
    pub bin: Vec<u8>,
}

/// `CodecMime` tables (matroskadec.c): mime prefix -> codec id.
pub const MKV_IMAGE_MIME_TAGS: &[(&str, i32)] = &[
    ("image/gif", AV_CODEC_ID_GIF),
    ("image/jpeg", AV_CODEC_ID_MJPEG),
    ("image/png", AV_CODEC_ID_PNG),
    ("image/tiff", AV_CODEC_ID_TIFF),
];

/// `mkv_mime_tags`: non-image attachments.
pub const MKV_MIME_TAGS: &[(&str, i32)] = &[
    ("application/x-truetype-font", AV_CODEC_ID_TTF),
    ("application/x-font", AV_CODEC_ID_TTF),
    ("application/vnd.ms-opentype", AV_CODEC_ID_OTF),
    ("binary", AV_CODEC_ID_BIN_DATA),
];

/// The `CodecMime` lookup loop: `av_strstart(mime, table[i].str, NULL)`.
/// The C table ends with `{"", AV_CODEC_ID_NONE}`, so no match means NONE.
#[must_use]
pub fn codec_id_from_mime(mime: &str, table: &[(&str, i32)]) -> i32 {
    for &(tag, id) in table {
        if av_strstart(mime, tag).is_some() {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_add_attached_pic(s, st, NULL, &buf, 0)` with the `buf` branch: the
/// picture becomes the stream's inline `attached_pic` packet, the stream is
/// marked attached-picture and its codec type is forced to video.
pub fn add_attached_pic(st: &mut AVStream, data: &[u8]) {
    let mut pkt = AVPacket::new(data);
    st.disposition |= disposition::ATTACHED_PIC;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    pkt.stream_index = st.index;
    pkt.flags |= pkt_flag::KEY;
    st.attached_pic = Some(pkt);
}

/// `get_mimetype()` (matroskaenc.c) over the stream's metadata slice.
#[must_use]
pub fn get_mimetype(st: &AVStream) -> Option<&str> {
    if let Some((_, value)) = st
        .metadata
        .iter()
        .find(|(k, _)| rustmpeg_util::opt::av_strcasecmp(k, "mimetype") == 0)
    {
        return Some(value);
    }
    if st.codecpar.codec_id != AV_CODEC_ID_NONE {
        if let Some(desc) = avcodec_descriptor_get(st.codecpar.codec_id) {
            if let Some(mime) = desc.mime_types.first() {
                return Some(mime);
            }
        }
        if st.codecpar.codec_id == AV_CODEC_ID_TEXT {
            return Some("text/plain");
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mime_tables_are_prefix_matches() {
        assert_eq!(
            codec_id_from_mime("image/png", MKV_IMAGE_MIME_TAGS),
            AV_CODEC_ID_PNG
        );
        assert_eq!(
            codec_id_from_mime("image/jpeg; charset=x", MKV_IMAGE_MIME_TAGS),
            AV_CODEC_ID_MJPEG
        );
        assert_eq!(
            codec_id_from_mime("application/x-font-ttf", MKV_MIME_TAGS),
            AV_CODEC_ID_TTF
        );
        assert_eq!(
            codec_id_from_mime("application/vnd.ms-opentype", MKV_MIME_TAGS),
            AV_CODEC_ID_OTF
        );
        assert_eq!(
            codec_id_from_mime("binary", MKV_MIME_TAGS),
            AV_CODEC_ID_BIN_DATA
        );
        assert_eq!(
            codec_id_from_mime("text/plain", MKV_MIME_TAGS),
            AV_CODEC_ID_NONE
        );
        // The C sentinel "" would match anything, but it is only reached
        // after every real entry, so an unknown mime stays NONE.
        assert_eq!(
            codec_id_from_mime("", MKV_IMAGE_MIME_TAGS),
            AV_CODEC_ID_NONE
        );
    }

    #[test]
    fn attached_pic_fields() {
        let mut st = AVStream::new(7);
        add_attached_pic(&mut st, &[1, 2, 3]);
        assert_eq!(
            st.disposition & disposition::ATTACHED_PIC,
            disposition::ATTACHED_PIC
        );
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        let pic = st.attached_pic.expect("pic");
        assert_eq!(pic.stream_index, 7);
        assert_eq!(pic.data(), &[1, 2, 3]);
        assert_eq!(pic.flags & pkt_flag::KEY, pkt_flag::KEY);
    }

    #[test]
    fn mimetype_prefers_metadata_then_descriptor() {
        let mut st = AVStream::new(0);
        st.codecpar.codec_id = AV_CODEC_ID_TTF;
        assert_eq!(get_mimetype(&st), Some("application/x-truetype-font"));
        st.metadata
            .push(("mimetype".to_string(), "application/x-font".to_string()));
        assert_eq!(get_mimetype(&st), Some("application/x-font"));
        st.metadata.clear();
        st.codecpar.codec_id = AV_CODEC_ID_TEXT;
        assert_eq!(get_mimetype(&st), Some("text/plain"));
        st.codecpar.codec_id = AV_CODEC_ID_NONE;
        assert_eq!(get_mimetype(&st), None);
    }
}
