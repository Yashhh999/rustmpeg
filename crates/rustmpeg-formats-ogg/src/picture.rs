//! Attached pictures from Ogg Vorbis comments
//! (`vorbis_parse_single_comment` in `libavformat/oggparsevorbis.c` +
//! `ff_flac_parse_picture` from `libavformat/flac_picture.c`, release/9.1).
//!
//! The `METADATA_BLOCK_PICTURE` comment value is a base64-encoded FLAC
//! picture block. The payload parser is the shared upstream helper already
//! ported by `rustmpeg-formats-flac` (`flac_picture.c` serves both the FLAC
//! demuxer and the Ogg comment parser), so this crate depends on it instead
//! of duplicating the port.
//!
//! This module adds the Ogg-specific stream side: `ff_add_attached_pic` +
//! `ff_flac_parse_picture` create a new `AVStream` with
//! `AV_DISPOSITION_ATTACHED_PIC`, `AVMEDIA_TYPE_VIDEO`, the image codec id,
//! width/height, the picture payload as the inline `attached_pic` packet and
//! the `comment`/`title` metadata.

use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;
use rustmpeg_format_core::context::{AVFormatContext, disposition};
use rustmpeg_formats_flac::picture::{
    ID3V2_PICTURE_TYPES, PictureParseOptions, parse_picture_payload,
};
use rustmpeg_util::{AVPacket, AVRational};

/// `ff_flac_parse_picture(s, &pict, pict_size, 0)`'s stream handling.
///
/// The picture block has already been base64-decoded by the caller.
/// `Ok(0)` means the C function returned 0 without adding a stream (too
/// short, unknown mimetype, invalid lengths...), `Ok(1)` that the attached
/// picture stream was added.
///
/// # Errors
///
/// Returns the negative AVERROR the FLAC picture parser produces for
/// invalid data (only reachable with `AV_EF_EXPLODE`, which the Ogg caller
/// does not set).
pub fn parse_picture(ctx: &mut AVFormatContext, buf: &[u8]) -> Result<usize, i32> {
    let Some(pic) = parse_picture_payload(buf, buf.len(), PictureParseOptions::default())?
    else {
        return Ok(0);
    };

    // ff_add_attached_pic(s, NULL, NULL, &data, 0): new stream, disposition,
    // video codec type and the picture packet (stream index + key flag).
    let st = ctx.new_stream();
    // avformat_new_stream() default for input formats:
    // avpriv_set_pts_info(st, 33, 1, 90000).
    st.time_base = AVRational::new(1, 90000);
    st.disposition |= disposition::ATTACHED_PIC;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    let mut pkt = AVPacket::new(&pic.data);
    pkt.stream_index = st.index;
    pkt.flags |= rustmpeg_util::pkt_flag::KEY;
    st.attached_pic = Some(pkt);

    // ff_flac_parse_picture: codec id (PNG signature may have overridden the
    // mime mapping), dimensions and dictionary entries.
    st.codecpar.codec_id = pic.codec_id;
    st.codecpar.width = pic.width;
    st.codecpar.height = pic.height;
    st.metadata.push((
        "comment".to_string(),
        ID3V2_PICTURE_TYPES[pic.pic_type as usize].to_string(),
    ));
    if !pic.description.is_empty() {
        // C NUL-terminates the description; keep the bytes before the NUL.
        let end = pic
            .description
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(pic.description.len());
        st.metadata.push((
            "title".to_string(),
            String::from_utf8_lossy(&pic.description[..end]).to_string(),
        ));
    }
    Ok(1)
}
