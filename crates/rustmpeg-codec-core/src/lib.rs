//! `rustmpeg-codec-core` Ã¢â‚¬â€ libavcodec core surface: codec IDs, stream
//! parameters, and the send/receive Decoder/Encoder/Parser/BSF traits
//! with a first-match registry (mirroring `avcodec_find_decoder/encoder`).
//!
//! Concrete codecs live in the sharded `rustmpeg-codecs-*` crates.

#![forbid(unsafe_code)]

pub mod ac3;
pub mod audio_frame_queue;
pub mod audiodsp;
pub mod avcodec;
pub mod blockdsp;
pub mod bsf;
pub mod bswapdsp;
pub mod cabac;
pub mod canopus;
pub mod codec_desc;
pub mod codec_id;
pub mod codec_par;
pub mod decode;
pub mod encode;
pub mod gain_map;
pub mod hashtable;
pub mod hpeldsp;
pub mod itut35;
pub mod mpeg4audio;
pub mod null;
pub mod options;
pub mod packet;
pub mod parser;
pub mod pixblockdsp;
pub mod profiles;
pub mod qpeldsp;
pub mod raw;
pub mod rl;
pub mod tpeldsp;
pub mod traits;
pub mod utils;
pub mod version;
pub mod videodsp;
pub mod aandcttab;
pub mod cfhdencdsp;
pub mod faandct;
pub mod fdctdsp;
pub mod idctdsp;
pub mod jfdctfst;
pub mod jfdctint;
pub mod jrevdct;
pub mod mpegvideoencdsp;
pub mod simple_idct;
pub mod avdct;
pub mod dct32;
pub mod h264chroma;
pub mod h264idct;
pub mod intrax8dsp;
pub mod mpegutils;

pub use codec_desc::{
    avcodec_descriptor_get, avcodec_descriptor_get_by_name, avcodec_descriptor_next,
    avcodec_get_name, avcodec_get_type, avcodec_profile_name, AVCodecDescriptor,
    CODEC_DESCRIPTORS,
};
pub use avcodec::{
    avcodec_alloc_context3, avcodec_close, avcodec_find_decoder, avcodec_find_decoder_by_name,
    avcodec_find_encoder, avcodec_find_encoder_by_name, avcodec_flush_buffers, avcodec_free_context,
    avcodec_is_open, avcodec_open2, avcodec_parameters_from_context,
    avcodec_parameters_to_context, avcodec_receive_frame, avcodec_receive_packet,
    avcodec_send_frame, avcodec_send_packet, ff_codec_close, AVCodec, AVCodecContext,
    AVCodecHandle, AVCodecInstance, AVCodecInternal, AVCodecKind,
};
pub use options::{avcodec_get_class, avcodec_options, CtxField};
pub use profiles::AVProfile;
pub use codec_par::{ChannelLayout, AVCodecParameters};
pub use traits::{
    BitstreamFilter, CodecRegistry, Decoder, Encoder, IdentityPcmDecoder, IdentityPcmEncoder,
    Parser, AVERROR_EAGAIN,
};

