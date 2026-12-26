//! `rustmpeg-bitstream` — zero-copy bit/byte readers and writers.
//!
//! Ports of the `libavcodec/get_bits.h` / `put_bits.h` cache machines and
//! the Exp-Golomb readers in `golomb.h`, with upstream-exact checked-mode
//! clamping/zero-fill semantics. A two-level VLC decode (`vlc.rs`) lands
//! with the first codec wave; the table construction rules are documented
//! in `.rustmpeg/contexts/ctx_bitstream.md`.

#![forbid(unsafe_code)]

pub mod bitstream;
pub mod bitstream_vlc;
pub mod bytestream;
pub mod golomb;
pub mod inflate;
pub mod golomb_tables;
pub mod mathops;
pub mod mathops_extra;
pub mod rangecoder;
pub mod reader;
pub mod unary;
pub mod vlc_multi;
pub mod writer;

pub use golomb::{
    dirac_get_se_golomb, dirac_se_from_ue, get_interleaved_se_golomb, get_interleaved_ue_golomb,
    get_se_golomb, get_se_golomb_long, get_ue_golomb, get_ue_golomb_31, get_ue_golomb_long,
    put_se_golomb, put_ue_golomb, se_from_ue,
};
pub use reader::{sign_extend32, GetBitContext};
pub use rangecoder::{
    ff_build_rac_states, ff_rac_terminate, get_rac, get_rac_count, put_rac, refill,
    renorm_encoder, RangeCoder, MAX_OVERREAD,
};
pub use writer::{ff_copy_bits, ff_put_string, PutBitContext, BUF_BITS};

pub use bytestream::{GetByteContext, PutByteContext};
pub use unary::{get_unary, get_unary_0_33, get_unary_0_9};

pub use inflate::{deflate_zlib_fixed, deflate_zlib_stored, inflate_raw, inflate_zlib};

pub mod vlc;
pub use vlc::{
    ff_init_vlc, ff_init_vlc_from_codes, ff_mjpeg_build_vlc, ff_vlc_init_from_lengths,
    ff_vlc_init_sparse, get_vlc2, get_vlc2_e, vlc_max_depth, VlcCode, VlcElem, VlcTable,
    VLC_DEFAULT_BITS, VLC_INVALID_ELEM, VLC_MAX_CODEBITS,
};

pub use bitstream::{BitstreamContextBe, BitstreamContextLe};

pub use mathops_extra::{
    ff_sqrt, fastdiv, pack_2s16, pack_2s8, pack_2u8, pack_2u16, pack_4s8, pack_4u8, FF_INVERSE,
    FF_SQRT_TAB, MAX_NEG_CROP,
};
pub use vlc_multi::{
    ff_vlc_free_multi, ff_vlc_init_multi_from_lengths, VLCBaseType, VLC_MULTI_MAX_SYMBOLS,
    VlcMulti, VlcMultiElem, RL_VLC_ELEM,
};
