//! `rustmpeg-format-core` Ã¢â‚¬â€ libavformat core: contexts, AVIO, and the
//! demuxer/muxer trait + registry surface. Concrete containers live in
//! the sharded `rustmpeg-formats-*` crates.

#![forbid(unsafe_code)]

pub mod av1;
pub mod avformat;
pub mod avio;
pub mod aviobuf;
pub mod avc;
pub mod avlanguage;
pub mod codecstring;
pub mod context;
pub mod data_uri;
pub mod dca_sample_rate_tab;
pub mod demux;
pub mod demux_utils;
pub mod dv;
pub mod dvdclut;
pub mod dvbtxt;
mod bits;
mod errno;
pub mod evc;
pub mod format;
pub mod framehash;
pub mod hashenc;
pub mod hevc;
pub mod hlsplaylist;
pub mod h2645_parse;
pub mod httpcookie;
pub mod httpauth;
pub mod id3v1;
pub mod ip;
pub mod jpegtables;
pub mod lcevc;
pub mod metadata;
pub mod mpegaudiotabs;
pub mod mpeg4audio_sample_rates;
pub mod mpegps;
pub mod mux;
pub mod mux_utils;
pub mod nal;
pub mod opus_frame_duration_tab;
pub mod options;
pub mod os_support;
pub mod packet_list;
pub mod protocols;
pub mod qtpalette;
pub mod rawutils;
pub mod replaygain;
pub mod rmsipr;
pub mod rtmpdh;
pub mod rtmpdigest;
pub mod rtp;
pub mod rtpdec;
pub mod rtpenc;
pub mod s337m;
pub mod sauce;
pub mod seek;
pub mod srtp;
pub mod tee_common;
pub mod to_upper4;
pub mod urldecode;
pub mod url;
pub mod utils;
pub mod version;
pub mod vpcc;

pub use avio::{
    AVIO_FLAG_DIRECT, AVIO_FLAG_NONBLOCK, AVIO_FLAG_READ, AVIO_FLAG_READ_WRITE, AVIO_FLAG_WRITE,
    AVIO_SEEKABLE_NORMAL, AVIO_SEEKABLE_TIME, AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD,
    AVSEEK_FLAG_BYTE, AVSEEK_FLAG_FRAME, AVSEEK_FORCE, AVSEEK_SIZE, AvioRead, AvioWrite, FileIo,
    MemoryIo, URL_PROTOCOL_FLAG_NESTED_SCHEME, URL_PROTOCOL_FLAG_NETWORK,
};
pub use aviobuf::{
    AV_INPUT_BUFFER_PADDING_SIZE, AVIOContext, AVIODataMarkerType, DynBuffer, IO_BUFFER_SIZE,
    NETWORK_IO_BUFFER_SIZE, ReadPacketFn, SHORT_SEEK_THRESHOLD, SeekFn, UpdateChecksumFn,
    WriteDataTypeFn, WritePacketFn, avio_close_dyn_buf, avio_context_free, avio_get_dyn_buf,
    avio_open_dyn_buf, ff_crc04C11DB7_update, ff_crcA001_update, ff_crcEDB88320_update,
    ffio_close_null_buf, ffio_free_dyn_buf, ffio_open_dyn_packet_buf, ffio_open_null_buf,
    ffio_reset_dyn_buf,
};
pub use context::{
    AV_TIME_BASE, AV_TIME_BASE_Q, AVFormatContext, AVStream, DemuxerRegistry, InputFormat,
    OutputFormat, discard, disposition, flags, probe_score,
};
pub use packet_list::{
    FF_PACKETLIST_FLAG_PREPEND, PacketList, ff_packet_list_free, ff_packet_list_get,
    ff_packet_list_put,
};
pub use rawutils::{
    AVPALETTE_COUNT, AVPALETTE_SIZE, CONTAINS_PAL, ff_get_packet_palette, ff_reshuffle_raw_rgb,
};
pub use url::{
    AVIOInterruptCB, FILE_PROTOCOL, MEM_PROTOCOL, URLContext, URLPrivData, URLProtocol,
    UrlProtocolRegistry, avio_check, avio_close, avio_closep, avio_find_protocol_name, avio_open,
    avio_open2, ffio_fdopen, ffio_open_whitelist, ffurl_alloc, ffurl_close, ffurl_closep,
    ffurl_connect, ffurl_get_short_seek, ffurl_open_whitelist, ffurl_read_complete, ffurl_read2,
    ffurl_seek2, ffurl_size, ffurl_write2,
};

