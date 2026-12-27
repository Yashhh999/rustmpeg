//! audio encoder psychoacoustic model — literal port of `libavcodec/psymodel.c`
//! (FFmpeg release/9.1) together with the types, constants and macros of
//! `libavcodec/psymodel.h`.
//!
//! Upstream, `psymodel.c` is the codec-independent plumbing shared by the
//! psychoacoustic models of the audio encoders (today only the AAC encoder
//! calls it).  It owns:
//!
//! * [`ff_psy_init`] — allocate the per-channel / per-group state, copy the
//!   scalefactor-band tables, assign channels to groups (with the virtual
//!   coupling channels that double the channel count) and dispatch to the
//!   codec-specific [`FFPsyModel::init`];
//! * [`ff_psy_find_group`] — walk the group table to locate the
//!   [`FFPsyChannelGroup`] a channel belongs to;
//! * [`ff_psy_end`] — dispatch to [`FFPsyModel::end`] and free the state.
//!
//! # Rust mapping notes
//!
//! * `AVCodecContext *avctx` is reduced to [`PsyAvContext`], the six fields
//!   the model reads (`ch_layout.nb_channels`, `codec_id`, `cutoff`, and for
//!   the `AAC_CUTOFF` macros `flags`, `sample_rate`, `bit_rate`).  This
//!   mirrors the sibling ports (`rustmpeg-codecs-audio`'s `aacenc_psy`,
//!   `rustmpeg-codecs-video`'s `opus_enc_psy`) and keeps [`FFPsyContext`]
//!   lifetime-free.
//! * `FFPsyChannel *ch[PSY_MAX_CHANS]` (pointers into the `ch` arena) is
//!   stored as `[Option<usize>; PSY_MAX_CHANS]` — the index into
//!   [`FFPsyContext::ch`].  `None` is C `NULL` (the `av_calloc` zero fill for
//!   the slots `j >= num_ch * 2`).  The C pointer is always `&ctx->ch[k]` for
//!   a monotonically increasing `k`, so the index is the complete observable
//!   state.
//! * The four heap arrays (`ch`, `group`, `bands`, `num_bands`) are
//!   `Option<Vec<_>>`: `None` is C `NULL`, which is observable (the
//!   `AVERROR(ENOMEM)` check, `av_freep` zeroing, and a zero-initialised
//!   context).  A zero-size `av_calloc`/`av_memdup` still returns a non-NULL
//!   block in C, modelled as `Some(vec![])`.
//! * `uint8_t **bands` is deep-copied into `Vec<Vec<u8>>`.  C only copies the
//!   array of pointers and keeps the caller's band arrays alive by reference;
//!   the deep copy makes the context self-contained with identical values.
//! * `void *model_priv_data` is `Option<Box<dyn Any>>` (type-erased owned
//!   storage, the safe-Rust stand-in for the model's `void *`).
//! * `int *window_sizes` is `Option<Box<[i32]>>`.  The generic psymodel never
//!   reads it; it exists so the struct matches the header.
//! * `av_calloc` / `av_memdup` / `av_freep` semantics are transcribed from
//!   `libavutil/mem.c`: the `size_mult` overflow check, the `INT_MAX`
//!   (`av_max_alloc` default) ceiling, the non-NULL 1-byte block for a
//!   zero-size request, and `av_freep`'s free-then-NULL.
//!
//! # Documented limits (C UB / out-of-scope surfaces)
//!
//! * `ff_psy_init` with `codec_id != AV_CODEC_ID_AAC` leaves `ctx.model`
//!   untouched.  C then evaluates `ctx->model->init` on whatever the caller
//!   zero-initialised (a `NULL` dereference, i.e. UB, for a zeroed context).
//!   The Rust port treats `None` as "no model" and returns 0; pre-setting
//!   `ctx.model` before the call is honoured exactly like C (this is how the
//!   model-dispatch path is oracle-tested).
//! * `extern const FFPsyModel ff_aac_psy_model` is defined in
//!   `libavcodec/aacpsy.c`, which is *not* part of this crate (the AAC model
//!   is ported in `rustmpeg-codecs-audio`'s `aacenc_psy`).  [`FF_AAC_PSY_MODEL`]
//!   is therefore a placeholder carrying the upstream model name and `None`
//!   function pointers; when `aacpsy.c` is ported into this crate its
//!   functions must be wired into that static.  The model-dispatch logic
//!   itself is fully exercised through a caller-supplied model.
//! * Out-of-bounds group/channel geometry is not reproducible safely: C
//!   writes/reads out of bounds (UB) when the `group_map` sums to more than
//!   `nb_channels`, when `num_ch * 2 > PSY_MAX_CHANS`, when `group_map` is
//!   shorter than `num_groups`, or when `bands`/`num_bands` are shorter than
//!   `num_lens`.  The Rust port panics on the corresponding indexing.
//! * `ff_psy_find_group` with a negative `channel` indexes `group[-1]` in C
//!   (UB); the Rust port panics.  A `channel` past the last group walks off
//!   the table in C (UB); the Rust port panics.  A group with `num_ch == 0`
//!   (`group_map[i] == 255`, which wraps to 0 in the `uint8_t` field) loops
//!   forever in both.
//! * `AAC_CUTOFF_FROM_BITRATE` with `channels == 0` divides by zero (C UB,
//!   typically SIGFPE); the Rust port panics.  The `bit_rate/channels*15`
//!   product is signed overflow in C (UB, gcc wraps); the port uses
//!   `wrapping_mul` to match gcc's codegen.
//! * `ff_psy_init` / `ff_psy_end` are `av_cold` upstream; the port uses
//!   `#[cold]`.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::precedence,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unnecessary_cast,
    clippy::wildcard_imports,
    non_upper_case_globals
)]

use std::any::Any;

pub use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AAC, AV_CODEC_ID_NONE};
use rustmpeg_util::averror;

// ---------------------------------------------------------------------------
// Constants (psymodel.h)
// ---------------------------------------------------------------------------

/// `PSY_MAX_BANDS` — maximum possible number of bands.
pub const PSY_MAX_BANDS: usize = 128;
/// `PSY_MAX_CHANS` — maximum number of channels.
pub const PSY_MAX_CHANS: usize = 20;

/// `AV_CODEC_FLAG_QSCALE` (avcodec.h) — used by the `AAC_CUTOFF` macro.
pub const AV_CODEC_FLAG_QSCALE: i32 = 1 << 1;

/// POSIX `ENOMEM`.
const ENOMEM: i32 = 12;
/// `AVERROR(ENOMEM)` — returned by [`ff_psy_init`] when an allocation fails.
pub const AVERROR_ENOMEM: i32 = averror(ENOMEM);

// ---------------------------------------------------------------------------
// C struct sizes (x86-64 SysV / Windows x64 — identical for these types).
// Used to reproduce av_calloc's size_mult / av_max_alloc ceiling exactly.
// ---------------------------------------------------------------------------

/// `sizeof(FFPsyBand)` = 4 + 4 + 4 + 4.
const SIZEOF_FFP_SY_BAND: usize = 16;
/// `sizeof(FFPsyChannel)` = 128 * 16 + 4, alignment 4.
const SIZEOF_FFP_SY_CHANNEL: usize = 128 * SIZEOF_FFP_SY_BAND + 4;
/// `sizeof(FFPsyChannelGroup)` = 20 * 8 + 1 + 128, padded to alignment 8.
const SIZEOF_FFP_SY_CHANNEL_GROUP: usize = 296;
/// `av_max_alloc` default ceiling (`INT_MAX`).
const AV_MAX_ALLOC_SIZE: usize = i32::MAX as usize;
/// `sizeof(uint8_t *)` / `sizeof(int *)` on the target.
const SIZEOF_PTR: usize = 8;
/// `sizeof(int)`.
const SIZEOF_INT: usize = 4;

// ---------------------------------------------------------------------------
// Types (psymodel.h)
// ---------------------------------------------------------------------------

/// `FFPsyBand` — single band psychoacoustic information.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FFPsyBand {
    pub bits: i32,
    pub energy: f32,
    pub threshold: f32,
    /// Energy spread over the band.
    pub spread: f32,
}

/// `FFPsyChannel` — single channel psychoacoustic information.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FFPsyChannel {
    /// Channel bands information.
    pub psy_bands: [FFPsyBand; PSY_MAX_BANDS],
    /// Total PE for this channel.
    pub entropy: f32,
}

impl Default for FFPsyChannel {
    fn default() -> Self {
        // `[FFPsyBand; 128]` has no `Default` impl; build it by repetition.
        Self {
            psy_bands: [FFPsyBand::default(); PSY_MAX_BANDS],
            entropy: 0.0,
        }
    }
}

/// `FFPsyChannelGroup` — psychoacoustic information for an arbitrary group
/// of channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FFPsyChannelGroup {
    /// C: `FFPsyChannel *ch[PSY_MAX_CHANS]` — pointers to the individual
    /// channels in the group.  Rust: index into [`FFPsyContext::ch`]
    /// (`None` = C `NULL`).
    pub ch: [Option<usize>; PSY_MAX_CHANS],
    /// Number of channels in this group.
    pub num_ch: u8,
    /// Allow coupling for this band in the group.
    pub coupling: [u8; PSY_MAX_BANDS],
}

impl Default for FFPsyChannelGroup {
    fn default() -> Self {
        // `[u8; 128]` has no `Default` impl; build it by repetition.
        Self {
            ch: [None; PSY_MAX_CHANS],
            num_ch: 0,
            coupling: [0; PSY_MAX_BANDS],
        }
    }
}

/// `FFPsyWindowInfo` — windowing related information.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FFPsyWindowInfo {
    /// Window type (short/long/transitional, etc.) — current, previous and
    /// next.
    pub window_type: [i32; 3],
    /// Window shape (sine/KBD/whatever).
    pub window_shape: i32,
    /// Number of windows in a frame.
    pub num_windows: i32,
    /// Window grouping (for e.g. AAC).
    pub grouping: [i32; 8],
    /// Maximum absolute normalized intensity in the given window for clip
    /// avoidance.
    pub clipping: [f32; 8],
    /// C: `int *window_sizes` — sequence of window sizes inside one frame
    /// (for e.g. WMA).  Rust: owned copy; the generic psymodel never reads
    /// it.
    pub window_sizes: Option<Box<[i32]>>,
}

/// The anonymous `struct { int size; int bits; int alloc; } bitres;`
/// member of [`FFPsyContext`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitRes {
    /// Size of the bit reservoir in bits.
    pub size: i32,
    /// Number of bits used in the bit reservoir.
    pub bits: i32,
    /// Number of bits allocated by the psy, or -1 if no allocation was done.
    pub alloc: i32,
}

/// `FFPsyWindowInfo (*window)(FFPsyContext *ctx, const float *audio,
/// const float *la, int channel, int prev_type)`.
pub type PsyWindowFn =
    fn(&mut FFPsyContext, &[f32], Option<&[f32]>, i32, i32) -> FFPsyWindowInfo;
/// `void (*window_pair)(FFPsyContext *ctx, const float *audio0,
/// const float *la0, const float *audio1, const float *la1, int channel0,
/// int channel1, int prev_type0, int prev_type1, FFPsyWindowInfo wi[2])`.
pub type PsyWindowPairFn = fn(
    &mut FFPsyContext,
    &[f32],
    Option<&[f32]>,
    &[f32],
    Option<&[f32]>,
    i32,
    i32,
    i32,
    i32,
    &mut [FFPsyWindowInfo; 2],
);
/// `void (*analyze)(FFPsyContext *ctx, int channel, const float **coeffs,
/// const FFPsyWindowInfo *wi)`.
pub type PsyAnalyzeFn = fn(&mut FFPsyContext, i32, &[&[f32]], &[FFPsyWindowInfo]);

/// `FFPsyModel` — codec-specific psychoacoustic model implementation.
// The vtable is a struct of function pointers; comparing them is what C's
// `ctx->model == &ff_aac_psy_model` does, so keep PartialEq/Eq but silence
// the (unreliable-address) lint on the derived comparisons.
#[allow(unpredictable_function_pointer_comparisons)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FFPsyModel {
    pub name: Option<&'static str>,
    pub init: Option<fn(&mut FFPsyContext) -> i32>,
    pub window: Option<PsyWindowFn>,
    pub window_pair: Option<PsyWindowPairFn>,
    pub analyze: Option<PsyAnalyzeFn>,
    pub end: Option<fn(&mut FFPsyContext)>,
}

/// The `AVCodecContext` fields the psychoacoustic model reads.  C stores
/// `AVCodecContext *avctx` in [`FFPsyContext::avctx`]; the port copies the
/// six fields the model touches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsyAvContext {
    /// C: `avctx->ch_layout.nb_channels`.
    pub nb_channels: i32,
    /// C: `avctx->codec_id`.
    pub codec_id: i32,
    /// C: `avctx->cutoff`.
    pub cutoff: i32,
    /// C: `avctx->flags` (only the `AAC_CUTOFF` macro reads it).
    pub flags: i32,
    /// C: `avctx->sample_rate` (only the `AAC_CUTOFF` macro reads it).
    pub sample_rate: i32,
    /// C: `avctx->bit_rate` (only the `AAC_CUTOFF` macro reads it).
    pub bit_rate: i64,
}

/// `FFPsyContext` — context used by the psychoacoustic model.
pub struct FFPsyContext {
    /// C: `AVCodecContext *avctx` (reduced — see [`PsyAvContext`]).
    pub avctx: PsyAvContext,
    /// C: `const struct FFPsyModel *model` — encoder-specific model
    /// functions.
    pub model: Option<&'static FFPsyModel>,
    /// C: `FFPsyChannel *ch` — single channel information.
    pub ch: Option<Vec<FFPsyChannel>>,
    /// C: `FFPsyChannelGroup *group` — channel group information.
    pub group: Option<Vec<FFPsyChannelGroup>>,
    /// C: `int num_groups` — number of channel groups.  *Not* written by
    /// [`ff_psy_init`] (upstream leaves it to the caller).
    pub num_groups: i32,
    /// C: `int cutoff` — lowpass frequency cutoff for analysis.
    pub cutoff: i32,
    /// C: `int unbounded_pe` — PE reduction at a fixed reference quality,
    /// not the rate (quality-target coder owns the rate).
    pub unbounded_pe: i32,
    /// C: `uint8_t **bands` — scalefactor band sizes for possible frame
    /// sizes (deep-copied; C shallow-copies the pointer array).
    pub bands: Option<Vec<Vec<u8>>>,
    /// C: `int *num_bands` — number of scalefactor bands for possible
    /// frame sizes.
    pub num_bands: Option<Vec<i32>>,
    /// C: `int num_lens` — number of scalefactor band sets.  *Not* written
    /// by [`ff_psy_init`] (upstream leaves it to the caller).
    pub num_lens: i32,
    pub bitres: BitRes,
    /// C: `void *model_priv_data` — psychoacoustic model implementation
    /// private data.
    pub model_priv_data: Option<Box<dyn Any>>,
    /// C: `float pair_joint[16]` — encoder-fed per-CPE joint-tool candidacy
    /// fraction EMA; 0 = unseeded.
    pub pair_joint: [f32; 16],
    /// C: `uint8_t pair_decoupled[16]` — Schmitt state over `pair_joint`:
    /// 1 = joint tools dead on this pair.
    pub pair_decoupled: [u8; 16],
}

impl Default for FFPsyContext {
    /// A zero-initialised context, exactly like a C caller's `memset` /
    /// `= { 0 }`.
    fn default() -> Self {
        Self {
            avctx: PsyAvContext::default(),
            model: None,
            ch: None,
            group: None,
            num_groups: 0,
            cutoff: 0,
            unbounded_pe: 0,
            bands: None,
            num_bands: None,
            num_lens: 0,
            bitres: BitRes::default(),
            model_priv_data: None,
            pair_joint: [0.0; 16],
            pair_decoupled: [0; 16],
        }
    }
}

impl std::fmt::Debug for FFPsyContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FFPsyContext")
            .field("avctx", &self.avctx)
            .field("model", &self.model.and_then(|m| m.name))
            .field("ch", &self.ch)
            .field("group", &self.group)
            .field("num_groups", &self.num_groups)
            .field("cutoff", &self.cutoff)
            .field("unbounded_pe", &self.unbounded_pe)
            .field("bands", &self.bands)
            .field("num_bands", &self.num_bands)
            .field("num_lens", &self.num_lens)
            .field("bitres", &self.bitres)
            .field("model_priv_data", &self.model_priv_data.is_some())
            .field("pair_joint", &self.pair_joint)
            .field("pair_decoupled", &self.pair_decoupled)
            .finish()
    }
}

/// `extern const FFPsyModel ff_aac_psy_model;` (defined in
/// `libavcodec/aacpsy.c`).
///
/// The AAC psychoacoustic model itself (`psy_3gpp_init`, `psy_lame_window`,
/// `psy_3gpp_analyze`, `psy_3gpp_end`) is ported in `rustmpeg-codecs-audio`'s
/// `aacenc_psy` module (from `libavcodec/aacpsy.c`).  This crate does not
/// depend on it, so this static is the video crate's registration point: it
/// carries the upstream model name (`"3GPP TS 26.403-inspired model"`) and
/// `None` function pointers.  [`ff_psy_init`] installs it for
/// `AV_CODEC_ID_AAC` exactly like C installs `&ff_aac_psy_model`; because
/// `init` is `None`, `ff_psy_init` returns 0 without running a model init
/// (C would run `psy_3gpp_init`).  When `aacpsy.c` is ported into this
/// crate, wire its functions into this static.
pub static FF_AAC_PSY_MODEL: FFPsyModel = FFPsyModel {
    name: Some("3GPP TS 26.403-inspired model"),
    init: None,
    window: None,
    window_pair: None,
    analyze: None,
    end: None,
};

// ---------------------------------------------------------------------------
// AAC_CUTOFF_FROM_BITRATE / AAC_CUTOFF (psymodel.h)
// ---------------------------------------------------------------------------

/// `FFMIN` for `i64` (C ternary, not `i64::min` — identical for integers).
#[inline]
fn ffmin_i64(a: i64, b: i64) -> i64 {
    if a > b { b } else { a }
}

/// `FFMAX` for `i64`.
#[inline]
fn ffmax_i64(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

/// `AAC_CUTOFF_FROM_BITRATE(bit_rate, channels, sample_rate)`.
///
/// All arithmetic is `i64` (C promotes through `int64_t bit_rate`); division
/// truncates toward zero exactly like C89.  The `bit_rate/channels*15`
/// product uses `wrapping_mul` to match gcc's codegen for the C signed
/// overflow (UB) case.  The final `i64 -> i32` cast is C's implementation-
/// defined `int64_t -> int` conversion (truncation).
///
/// # Panics
///
/// Panics if `channels == 0` (C divides by zero: UB).
#[inline]
#[must_use]
pub fn aac_cutoff_from_bitrate(bit_rate: i64, channels: i32, sample_rate: i32) -> i32 {
    if bit_rate != 0 {
        let ch = i64::from(channels);
        // FFMAX(bit_rate/channels/5, bit_rate/channels*15/32 - 5500)
        let a = bit_rate / ch / 5;
        let b = (bit_rate / ch).wrapping_mul(15) / 32 - 5500;
        let mx = ffmax_i64(a, b);
        // FFMIN3(mx, 3000 + bit_rate/channels/4, 12000 + bit_rate/channels/16)
        let c = 3000 + bit_rate / ch / 4;
        let d = 12000 + bit_rate / ch / 16;
        let inner = ffmin_i64(ffmin_i64(mx, c), d);
        // FFMIN3(inner, 22000, sample_rate / 2)
        let outer = ffmin_i64(ffmin_i64(inner, 22000), i64::from(sample_rate / 2));
        outer as i32
    } else {
        sample_rate / 2
    }
}

/// `AAC_CUTOFF(s)` — the cutoff derived from the codec context.
///
/// `(s->flags & AV_CODEC_FLAG_QSCALE) ? s->sample_rate / 2 :
/// AAC_CUTOFF_FROM_BITRATE(s->bit_rate, s->ch_layout.nb_channels, s->sample_rate)`.
///
/// # Panics
///
/// Panics if `s.nb_channels == 0` and the `QSCALE` flag is clear (C divides
/// by zero: UB).
#[inline]
#[must_use]
pub fn aac_cutoff(s: &PsyAvContext) -> i32 {
    if s.flags & AV_CODEC_FLAG_QSCALE != 0 {
        s.sample_rate / 2
    } else {
        aac_cutoff_from_bitrate(s.bit_rate, s.nb_channels, s.sample_rate)
    }
}

// ---------------------------------------------------------------------------
// av_calloc / av_memdup helpers (libavutil/mem.c semantics)
// ---------------------------------------------------------------------------

/// C: `av_calloc(avctx->ch_layout.nb_channels, 2 * sizeof(ctx->ch[0]))`.
///
/// `nb_channels` is an `int` converted to `size_t`: a negative value becomes
/// a huge `size_t`, overflows `size_mult` and yields `NULL`.  A zero-size
/// request still returns a non-NULL (empty) block.
fn av_calloc_channels(nb_channels: i32) -> Option<Vec<FFPsyChannel>> {
    let n = nb_channels as usize;
    let total = n.checked_mul(2 * SIZEOF_FFP_SY_CHANNEL)?;
    if total > AV_MAX_ALLOC_SIZE {
        return None;
    }
    // n * 2 elements; n * 2 cannot overflow once n * 4104 succeeded.
    Some(vec![FFPsyChannel::default(); n * 2])
}

/// C: `av_calloc(num_groups, sizeof(ctx->group[0]))`.
fn av_calloc_groups(num_groups: i32) -> Option<Vec<FFPsyChannelGroup>> {
    let n = num_groups as usize;
    let total = n.checked_mul(SIZEOF_FFP_SY_CHANNEL_GROUP)?;
    if total > AV_MAX_ALLOC_SIZE {
        return None;
    }
    Some(vec![FFPsyChannelGroup::default(); n])
}

/// C: `av_memdup(bands, num_lens * sizeof(ctx->bands[0]))`.
///
/// `NULL` input yields `NULL` regardless of `num_lens`; a zero-size request
/// with a non-NULL input yields a non-NULL (empty) block.  The Rust port
/// deep-copies each band array (C copies only the pointers).
fn av_memdup_bands(bands: Option<&[&[u8]]>, num_lens: i32) -> Option<Vec<Vec<u8>>> {
    let p = bands?;
    let n = num_lens as usize;
    // C: (size_t)num_lens * sizeof(uint8_t *) — unsigned wrap, then the
    // av_malloc INT_MAX ceiling.
    if n.wrapping_mul(SIZEOF_PTR) > AV_MAX_ALLOC_SIZE {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        // A short slice panics here; C would read out of bounds (UB).
        out.push(p[i].to_vec());
    }
    Some(out)
}

/// C: `av_memdup(num_bands, num_lens * sizeof(ctx->num_bands[0]))`.
fn av_memdup_num_bands(num_bands: Option<&[i32]>, num_lens: i32) -> Option<Vec<i32>> {
    let p = num_bands?;
    let n = num_lens as usize;
    if n.wrapping_mul(SIZEOF_INT) > AV_MAX_ALLOC_SIZE {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(p[i]);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// psymodel.c
// ---------------------------------------------------------------------------

/// `ff_psy_init` — initialize the psychoacoustic model.
///
/// C:
/// ```c
/// av_cold int ff_psy_init(FFPsyContext *ctx, AVCodecContext *avctx, int num_lens,
///                         const uint8_t **bands, const int* num_bands,
///                         int num_groups, const uint8_t *group_map, int cutoff)
/// ```
///
/// `bands` / `num_bands` are `Option` so C `NULL` is representable (it
/// triggers the `AVERROR(ENOMEM)` path through `av_memdup`).  `group_map` is
/// the per-group "channels in group - 1" byte array; it is never read when
/// `num_groups <= 0`.
///
/// # Panics
///
/// Panics on out-of-bounds group geometry (C UB — see the module docs):
/// `group_map` shorter than `num_groups`, `num_ch * 2 > PSY_MAX_CHANS`, or
/// `bands` / `num_bands` shorter than `num_lens`.
#[cold]
#[must_use]
pub fn ff_psy_init(
    ctx: &mut FFPsyContext,
    avctx: &PsyAvContext,
    num_lens: i32,
    bands: Option<&[&[u8]]>,
    num_bands: Option<&[i32]>,
    num_groups: i32,
    group_map: &[u8],
    cutoff: i32,
) -> i32 {
    // C: ctx->avctx = avctx;  (reduced: the model reads the fields by value)
    ctx.avctx = *avctx;
    // C: ctx->ch = av_calloc(avctx->ch_layout.nb_channels, 2 * sizeof(ctx->ch[0]));
    let ch = av_calloc_channels(avctx.nb_channels);
    // C: ctx->group = av_calloc(num_groups, sizeof(ctx->group[0]));
    let group = av_calloc_groups(num_groups);
    // C: ctx->bands = av_memdup(bands, num_lens * sizeof(ctx->bands[0]));
    let bands_copy = av_memdup_bands(bands, num_lens);
    // C: ctx->num_bands = av_memdup(num_bands, num_lens * sizeof(ctx->num_bands[0]));
    let num_bands_copy = av_memdup_num_bands(num_bands, num_lens);
    // C: ctx->cutoff = cutoff ? cutoff : avctx->cutoff;
    ctx.cutoff = if cutoff != 0 { cutoff } else { avctx.cutoff };

    // C assigns the (possibly NULL) pointers first, then checks them.
    ctx.ch = ch;
    ctx.group = group;
    ctx.bands = bands_copy;
    ctx.num_bands = num_bands_copy;

    // C: if (!ctx->ch || !ctx->group || !ctx->bands || !ctx->num_bands) {
    //        ff_psy_end(ctx); return AVERROR(ENOMEM); }
    if ctx.ch.is_none() || ctx.group.is_none() || ctx.bands.is_none() || ctx.num_bands.is_none() {
        ff_psy_end(ctx);
        return AVERROR_ENOMEM;
    }

    // C: /* assign channels to groups (with virtual channels for coupling) */
    // C: for (i = 0; i < num_groups; i++) {
    // C:     ctx->group[i].num_ch = group_map[i] + 1;
    // C:     for (j = 0; j < ctx->group[i].num_ch * 2; j++)
    // C:         ctx->group[i].ch[j] = &ctx->ch[k++];
    // C: }
    let mut k: i32 = 0;
    let mut i: i32 = 0;
    while i < num_groups {
        // C: group_map[i] is uint8_t; +1 is assigned to the uint8_t num_ch
        // field, so 255 wraps to 0.
        let num_ch = group_map[i as usize].wrapping_add(1);
        let group = ctx.group.as_mut().unwrap();
        group[i as usize].num_ch = num_ch;
        let mut j: i32 = 0;
        while j < num_ch as i32 * 2 {
            // C stores &ctx->ch[k++]; the index is the complete observable
            // state (the pointer is never dereferenced here).
            group[i as usize].ch[j as usize] = Some(k as usize);
            k += 1;
            j += 1;
        }
        i += 1;
    }

    // C: switch (ctx->avctx->codec_id) {
    // C: case AV_CODEC_ID_AAC: ctx->model = &ff_aac_psy_model; break; }
    if ctx.avctx.codec_id == AV_CODEC_ID_AAC {
        ctx.model = Some(&FF_AAC_PSY_MODEL);
    }
    // C: if (ctx->model->init) return ctx->model->init(ctx);
    // C: return 0;
    // (C dereferences a NULL ctx->model for non-AAC zeroed contexts — UB;
    // the port treats None as "no model".)
    if let Some(model) = ctx.model {
        if let Some(init) = model.init {
            return init(ctx);
        }
    }
    0
}

/// `ff_psy_find_group` — determine what group a channel belongs to.
///
/// C:
/// ```c
/// FFPsyChannelGroup *ff_psy_find_group(FFPsyContext *ctx, int channel)
/// {
///     int i = 0, ch = 0;
///     while (ch <= channel)
///         ch += ctx->group[i++].num_ch;
///     return &ctx->group[i-1];
/// }
/// ```
///
/// # Panics
///
/// Panics if `ctx.group` is `None` (C NULL dereference), if `channel < 0`
/// (C indexes `group[-1]`: UB), or if `channel` is past the last group
/// (C walks off the table: UB).
#[must_use]
pub fn ff_psy_find_group(ctx: &FFPsyContext, channel: i32) -> &FFPsyChannelGroup {
    let mut i: i32 = 0;
    let mut ch: i32 = 0;
    while ch <= channel {
        let group = ctx.group.as_ref().unwrap();
        ch += group[i as usize].num_ch as i32;
        i += 1;
    }
    let group = ctx.group.as_ref().unwrap();
    &group[(i - 1) as usize]
}

/// `ff_psy_end` — cleanup model context at the end.
///
/// C:
/// ```c
/// av_cold void ff_psy_end(FFPsyContext *ctx)
/// {
///     if (ctx->model && ctx->model->end)
///         ctx->model->end(ctx);
///     av_freep(&ctx->bands);
///     av_freep(&ctx->num_bands);
///     av_freep(&ctx->group);
///     av_freep(&ctx->ch);
/// }
/// ```
///
/// `ctx.model` is *not* cleared (C leaves it dangling too), so a second
/// `ff_psy_end` calls `model->end` again and the frees are no-ops.
#[cold]
pub fn ff_psy_end(ctx: &mut FFPsyContext) {
    if let Some(model) = ctx.model {
        if let Some(end) = model.end {
            end(ctx);
        }
    }
    // C: av_freep frees and sets the pointer to NULL; assigning None drops
    // the old Vec (freeing it) and leaves an empty slot.
    ctx.bands = None;
    ctx.num_bands = None;
    ctx.group = None;
    ctx.ch = None;
}

// ---------------------------------------------------------------------------
// Tests (unit — the differential oracle lives in
// tests/oracle_video_psymodel.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_header() {
        assert_eq!(PSY_MAX_BANDS, 128);
        assert_eq!(PSY_MAX_CHANS, 20);
        assert_eq!(AV_CODEC_FLAG_QSCALE, 2);
        assert_eq!(AVERROR_ENOMEM, -12);
        assert_eq!(SIZEOF_FFP_SY_BAND, 16);
        assert_eq!(SIZEOF_FFP_SY_CHANNEL, 2052);
        assert_eq!(SIZEOF_FFP_SY_CHANNEL_GROUP, 296);
        assert_eq!(std::mem::size_of::<FFPsyBand>(), 16);
    }

    #[test]
    fn aac_placeholder_is_installed_for_aac() {
        let mut ctx = FFPsyContext::default();
        let avctx = PsyAvContext {
            nb_channels: 2,
            codec_id: AV_CODEC_ID_AAC,
            ..Default::default()
        };
        let bands: [&[u8]; 1] = [&[16, 16, 16, 16]];
        let num_bands: [i32; 1] = [4];
        let ret = ff_psy_init(
            &mut ctx, &avctx, 1, Some(&bands), Some(&num_bands), 1, &[1], 0,
        );
        assert_eq!(ret, 0);
        assert!(ctx.model.is_some());
        assert!(std::ptr::eq(
            ctx.model.unwrap(),
            &FF_AAC_PSY_MODEL
        ));
        assert_eq!(ctx.cutoff, 0);
        ff_psy_end(&mut ctx);
        assert!(ctx.ch.is_none());
        assert!(ctx.group.is_none());
    }

    #[test]
    fn group_assignment_stereo() {
        let mut ctx = FFPsyContext::default();
        let avctx = PsyAvContext {
            nb_channels: 2,
            codec_id: AV_CODEC_ID_AAC,
            ..Default::default()
        };
        let bands: [&[u8]; 1] = [&[16, 16, 16, 16]];
        let num_bands: [i32; 1] = [4];
        assert_eq!(
            ff_psy_init(&mut ctx, &avctx, 1, Some(&bands), Some(&num_bands), 1, &[1], 0),
            0
        );
        let group = ctx.group.as_ref().unwrap();
        assert_eq!(group[0].num_ch, 2);
        assert_eq!(group[0].ch[0], Some(0));
        assert_eq!(group[0].ch[1], Some(1));
        assert_eq!(group[0].ch[2], Some(2));
        assert_eq!(group[0].ch[3], Some(3));
        assert_eq!(group[0].ch[4], None);
        // virtual coupling channels double the arena
        assert_eq!(ctx.ch.as_ref().unwrap().len(), 4);
        ff_psy_end(&mut ctx);
    }

    #[test]
    fn find_group_walks() {
        let mut ctx = FFPsyContext::default();
        let avctx = PsyAvContext {
            nb_channels: 6,
            codec_id: AV_CODEC_ID_AAC,
            ..Default::default()
        };
        let bands: [&[u8]; 1] = [&[16, 16, 16, 16]];
        let num_bands: [i32; 1] = [4];
        assert_eq!(
            ff_psy_init(
                &mut ctx, &avctx, 1, Some(&bands), Some(&num_bands), 3, &[1, 1, 1], 0,
            ),
            0
        );
        for (channel, want_first_ch) in [(0, 0), (1, 0), (2, 4), (3, 4), (4, 8), (5, 8)] {
            let g = ff_psy_find_group(&ctx, channel);
            assert_eq!(g.num_ch, 2);
            assert_eq!(g.ch[0], Some(want_first_ch));
        }
        ff_psy_end(&mut ctx);
    }

    #[test]
    fn enomem_when_bands_null() {
        let mut ctx = FFPsyContext::default();
        let avctx = PsyAvContext {
            nb_channels: 2,
            codec_id: AV_CODEC_ID_AAC,
            ..Default::default()
        };
        let num_bands: [i32; 1] = [4];
        let ret = ff_psy_init(&mut ctx, &avctx, 1, None, Some(&num_bands), 1, &[1], 0);
        assert_eq!(ret, AVERROR_ENOMEM);
        assert!(ctx.ch.is_none());
        assert!(ctx.group.is_none());
        assert!(ctx.bands.is_none());
        assert!(ctx.num_bands.is_none());
    }

    #[test]
    fn zero_size_alloc_is_non_null() {
        let mut ctx = FFPsyContext::default();
        let avctx = PsyAvContext {
            nb_channels: 0,
            codec_id: AV_CODEC_ID_AAC,
            ..Default::default()
        };
        let bands: [&[u8]; 0] = [];
        let num_bands: [i32; 0] = [];
        let ret = ff_psy_init(&mut ctx, &avctx, 0, Some(&bands), Some(&num_bands), 0, &[], 0);
        assert_eq!(ret, 0);
        // av_calloc(0, n) / av_memdup(p, 0) return non-NULL blocks.
        assert!(ctx.ch.is_some());
        assert!(ctx.group.is_some());
        assert!(ctx.bands.is_some());
        assert!(ctx.num_bands.is_some());
        ff_psy_end(&mut ctx);
    }

    #[test]
    fn cutoff_macro_vectors() {
        // AAC_CUTOFF_FROM_BITRATE(0, ...) == sample_rate / 2
        assert_eq!(aac_cutoff_from_bitrate(0, 2, 44100), 22050);
        assert_eq!(aac_cutoff_from_bitrate(0, 2, 48000), 24000);
        // 128 kb/s stereo: FFMAX(128000/2/5=12800, 128000/2*15/32-5500=24500)
        //   = 24500; FFMIN3(24500, 3000+16000=19000, 12000+4000=16000) = 16000;
        //   FFMIN3(16000, 22000, 22050) = 16000.
        assert_eq!(aac_cutoff_from_bitrate(128000, 2, 44100), 16000);
        // 64 kb/s stereo: FFMAX(6400, 64000/32*15-5500 = 24500-5500=19000)...
        //   64000/2=32000; *15/32 = 15000; -5500 = 9500; FFMAX(6400, 9500)=9500;
        //   FFMIN3(9500, 3000+8000=11000, 12000+2000=14000)=9500;
        //   FFMIN3(9500, 22000, 22050)=9500.
        assert_eq!(aac_cutoff_from_bitrate(64000, 2, 44100), 9500);
        // QSCALE flag short-circuits to sample_rate / 2.
        let s = PsyAvContext {
            flags: AV_CODEC_FLAG_QSCALE,
            sample_rate: 48000,
            bit_rate: 128000,
            nb_channels: 2,
            ..Default::default()
        };
        assert_eq!(aac_cutoff(&s), 24000);
        let s2 = PsyAvContext {
            flags: 0,
            ..s
        };
        assert_eq!(aac_cutoff(&s2), 16000);
    }
}
