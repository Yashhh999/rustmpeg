//! Minimal APE muxer path for writing APEv2 tags.
//!
//! FFmpeg registers only an APE demuxer (`ff_ape_demuxer` in
//! `libavformat/allformats.c`); there is no APE muxer. `ff_ape_write_tag()`
//! is instead called at the end of the WavPack (`wvenc.c`) and TTA
//! (`ttaenc.c`) muxer trailers. This module gives the APE crate the same
//! minimal shape so a tag can be written through the `OutputFormat` path:
//! packets are copied to the output verbatim and [`ApeMuxer::write_trailer`]
//! appends the APEv2 tag built from `AVFormatContext::metadata` by
//! [`crate::ape_tag::ape_write_tag`].
//!
//! Because the demuxer's packets carry the local `[nblocks][skip]` decoder
//! prefix (not bytes stored in the file), this muxer is a *tag* path, not a
//! container reconstruction: callers feed it the file-format payloads they
//! want to keep.
//!
//! Only format-level text metadata is written into the tag. Binary APEv2
//! items (cover art, attachments) belong to streams, and
//! `ff_ape_write_tag` never looks at stream metadata - see
//! [`crate::ape_tag::ape_write_tag`].

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{OutputFormat, AVFormatContext};
use rustmpeg_util::AVPacket;

use crate::ape_tag::ape_write_tag;

/// Minimal APE muxer: pass-through packets plus an APEv2 tag in the trailer.
#[derive(Debug, Default)]
pub struct ApeMuxer;

impl ApeMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for ApeMuxer {
    fn name(&self) -> &'static str {
        "ape"
    }

    fn long_name(&self) -> &'static str {
        "Monkey's Audio"
    }

    fn write_header(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        // avio_write(s, buf, size) returns immediately for size <= 0.
        if pkt.size() > 0 {
            io.avio_write(pkt.data())?;
        }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // The `ff_ape_write_tag(ctx)` call at the end of the WavPack/TTA
        // trailers.
        ape_write_tag(ctx, io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountingWriter {
        calls: usize,
        bytes: Vec<u8>,
    }

    impl AvioWrite for CountingWriter {
        fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
            self.calls += 1;
            self.bytes.extend_from_slice(data);
            Ok(data.len())
        }

        fn avio_flush(&mut self) -> Result<(), i32> {
            Ok(())
        }

        fn avio_tell(&mut self) -> i64 {
            self.bytes.len() as i64
        }
    }

    #[test]
    fn write_packet_skips_empty_packets_like_avio_write() {
        let mut mux = ApeMuxer::new();
        let mut ctx = AVFormatContext::new("out.ape");
        let mut w = CountingWriter {
            calls: 0,
            bytes: Vec::new(),
        };
        let empty = AVPacket::new(&[]);
        mux.write_packet(&mut ctx, &mut w, &empty).unwrap();
        assert_eq!(w.calls, 0, "avio_write(size <= 0) is a no-op");

        let data = AVPacket::new(b"abc");
        mux.write_packet(&mut ctx, &mut w, &data).unwrap();
        assert_eq!(w.calls, 1);
        assert_eq!(w.bytes, b"abc");
    }
}
