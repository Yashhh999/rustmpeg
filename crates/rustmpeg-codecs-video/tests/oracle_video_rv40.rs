//! Oracle tests for `libavcodec/rv40.c` (FFmpeg release/9.1) — RealVideo 4.0.
//!
//! # Coverage
//!
//! * **Table transcription differential** — every input table of
//!   `rv40vlc2.h` / `rv40data.h` / `rv34data.h` is embedded below as hex
//!   (ground truth copied from the C headers) and compared against the
//!   module's `pub const` transcriptions.
//! * **VLC construction** — all 124 tables build; the packed element count
//!   equals the C `aic_top_vlc[23590]` pool exactly; every codeword of every
//!   table round-trips through `get_vlc2` (symbol + bit consumption).
//! * **`get_dimension` / `rv40_parse_picture_size`** — standard 3-bit index
//!   path, the `-8`/`-10` escaped-index path, the 0xFF-run escape path and
//!   the `AVERROR_INVALIDDATA` out-of-bits path.
//! * **`ff_rv34_get_start_offset`** — all six size classes and the
//!   `i < 5` fall-through quirk.
//! * **`rv40_parse_slice_header`** — golden headers (I/P/B, with/without
//!   picture size, quant, vlc_set, pts, start offset) plus the three
//!   `AVERROR_INVALIDDATA` paths and the `av_image_check_size` rejection.
//! * **`rv40_decode_intra_types`** — first-slice-line top VLC, mode-2 pair
//!   VLC, mode-1 VLC, the `C == -1/0/2` tricky paths, and the history-row
//!   prediction across all four rows.
//! * **`rv40_decode_mb_info`** — P/B frames, skip runs, the neighbour
//!   majority vote, the escape (dquant) path and the `-1` overshoot.
//! * **`av_image_check_size`** — boundary dimensions (0, 1, INT_MAX,
//!   stride overflow).
//! * **Loop filter differential** — an independent literal transcription of
//!   `rv40_loop_filter` + `rv40_adaptive_loop_filter` + the `rv40dsp.c`
//!   kernels (no code shared with the module) compared against the port over
//!   random/edge macroblock patterns, all qscale values, all filter
//!   strengths, multiple rows and frame sizes around the 176x144 boundary.
//!
//! # System ffmpeg oracle
//!
//! Where a CLI surface exists the tests also compare against the system
//! `ffmpeg`/`ffprobe` 9.1 (walk `PATH`, skipping binaries whose `-version`
//! mentions "rustmpeg"; `ORACLE_FFMPEG`/`ORACLE_FFPROBE` override).  RV40
//! has no encoder in FFmpeg and no CLI surface dumps the internal VLC
//! tables or runs the loop filter in isolation, so the genuine oracle here
//! is `av_image_check_size` behaviour via `ffprobe`'s rawvideo demuxer
//! dimension validation (see `system_ffmpeg_av_image_check_size`).
//!
//! # Documented limits
//!
//! * No end-to-end RV40 decode: `rv34.c` (the slice/MB reconstruction loop)
//!   is a separate module (`rv34.rs`, PENDING), so no FATE sample can be
//!   decoded by this module alone.
//! * The loop-filter oracle transcribes the C logic independently and uses
//!   its own copies of the data tables (alpha/beta/clip/dither), so a
//!   wrong-table wiring in the port is caught.

// This is a literal-port oracle: C-style casts, single-letter names and
// many-argument signatures mirror libavcodec/rv40.c / rv40dsp.c on purpose.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::erasing_op,
    clippy::explicit_iter_loop,
    clippy::identity_op,
    clippy::many_single_char_names,
    clippy::manual_div_ceil,
    clippy::needless_borrow,
    clippy::needless_range_loop,
    clippy::nonminimal_bool,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unnecessary_cast
)]

// Auto-generated from the FFmpeg release/9.1 C headers (rv40vlc2.h, rv40data.h,
// rv34data.h) by gen_tables.py - the ground-truth transcription oracle.
pub const FIX_RV40_AIC_TOP_VLC_TAB_HEX: &str = "03 05 02 05 07 05 04 05 0f 03 08 04 01 04 0e 05 0c 05 0b 06 06 06 09 07 05 07 0d 07 0a 07 00 01";
pub const FIX_AIC_MODE2_VLC_SYMS_HEX: &str = "06 01 28 11 22 20 04 07 05 16 08 60 02 66 61 23 15 31 26 77 12 10 42 21 72 50 88 82 27 24 44 40 62 55 18 13 53 52 64 46 41 51 47 33 32 74 67 14 03 30 25 36 34 45 37 78 85 84 75 73 57 86 65 58 71 68 70 56 54 17 76 63 87 81 80 38 35 48 43 83 00 77 62 46 33 68 52 18 05 31 25 42 04 51 44 40 32 55 41 26 24 30 27 57 36 84 76 81 83 78 73 45 85 75 86 87 56 53 80 67 35 34 43 37 82 70 65 74 71 54 48 63 58 72 64 07 03 47 38 88 20 01 60 28 16 02 61 50 13 08 23 17 66 14 06 21 15 10 00 22 12 11 10 01 24 12 88 83 70 14 08 46 25 87 44 42 60 50 61 51 71 66 15 04 41 33 17 03 34 18 86 68 67 63 57 75 65 45 36 58 54 43 37 56 53 74 62 85 78 07 05 35 13 84 64 55 76 73 47 38 52 48 11 00 21 20 82 28 81 80 31 30 40 32 16 06 26 23 27 02 77 72 22 88 82 50 47 74 43 76 75 68 24 00 37 30 54 44 64 58 36 34 65 40 06 03 20 17 08 04 48 45 87 84 71 85 78 80 73 07 86 63 57 70 67 77 72 83 81 32 28 18 05 42 38 52 14 02 25 23 66 56 53 62 60 35 33 46 41 21 12 10 01 26 13 61 22 16 27 15 55 31 51 11 13 10 27 14 66 44 41 53 46 25 18 35 33 68 63 88 71 34 24 50 47 37 08 48 45 82 74 70 84 76 30 04 57 43 83 78 86 85 73 07 80 75 87 65 56 03 00 20 06 72 52 31 62 60 21 15 51 22 16 12 02 01 23 17 55 77 64 58 54 81 67 36 05 40 38 28 26 42 32 61 11 22 11 23 13 32 25 72 45 40 57 50 03 00 30 08 86 75 80 68 43 04 47 07 48 65 58 85 84 78 64 67 63 74 73 06 05 44 37 87 83 46 42 54 53 18 17 36 34 66 55 38 24 56 41 02 01 20 14 16 12 61 27 26 15 31 28 21 88 82 62 60 76 70 33 10 52 35 71 51 81 77 16 12 61 22 51 21 15 52 31 55 81 66 46 42 62 54 14 01 25 23 27 13 56 41 35 33 58 53 26 10 32 28 84 77 43 00 68 47 85 45 34 57 50 05 03 37 30 87 86 76 08 07 80 75 70 73 04 78 74 63 48 71 67 82 65 17 06 24 20 88 83 60 44 40 72 64 18 02 38 36 11 66 01 14 03 24 23 62 08 04 35 20 72 63 58 70 68 48 45 54 53 26 25 65 44 13 05 51 41 61 16 12 10 06 28 27 60 40 32 56 52 17 00 31 18 73 30 75 74 88 84 83 86 80 85 43 38 87 47 76 71 50 37 78 57 82 77 67 33 07 36 34 81 46 42 64 55 15 02 22 21 11 22 00 11 01 20 08 88 62 27 02 07 06 21 12 28 87 66 32 30 38 33 15 14 25 17 26 24 60 42 78 71 84 81 44 23 52 50 80 70 35 13 48 46 83 51 40 64 61 55 47 74 58 18 03 41 31 73 68 43 36 57 45 85 56 54 67 65 76 75 37 34 63 53 86 77 72 05 04 16 10 82 22 12 27 21 14 01 20 15 62 02 00 16 10 60 17 72 66 28 07 06 18 13 82 55 40 78 71 25 23 32 31 42 26 61 52 24 08 50 44 77 37 34 63 57 87 84 80 86 83 45 36 85 73 70 68 81 74 33 03 38 35 88 56 54 76 75 46 43 53 48 64 51 58 47 67 65 05 04 41 30 11 44 40 66 60 23 16 32 30 07 06 18 14 86 50 47 75 55 33 31 41 35 80 70 84 83 78 71 87 81 77 12 38 25 52 51 08 01 17 15 58 54 68 67 34 13 48 46 04 03 36 05 85 56 45 65 57 73 43 37 63 53 64 61 76 74 24 10 62 42 21 11 02 00 26 20 88 28 27 82 72 22 28 27 71 70 87 78 82 22 77 72 07 01 14 08 81 66 62 80 75 40 25 51 50 02 00 26 20 42 24 52 44 16 10 23 17 64 60 86 83 46 41 55 54 48 47 58 56 18 04 35 31 57 38 34 03 63 53 67 13 05 36 33 73 61 43 37 68 65 45 85 76 74 15 06 32 30 84 12 11 88 21 82 27 08 07 16 10 62 76 74 50 41 86 67 15 14 38 17 40 23 61 42 11 02 26 20 72 77 28 12 01 60 24 88 52 44 75 64 25 06 32 30 55 51 68 58 46 33 48 47 43 37 56 54 13 03 35 34 85 73 65 63 45 36 57 53 83 80 05 04 31 18 84 70 66 87 81 21 00 78 71 22 84 81 32 25 86 83 10 04 23 14 62 26 70 66 42 24 64 44 87 75 71 85 80 55 52 67 61 50 48 58 51 18 15 38 30 33 31 65 41 05 03 13 08 37 36 53 43 60 73 68 63 57 45 35 56 54 78 76 40 34 47 46 06 01 17 07 77 28 02 00 12 11 88 72 27 20 16 74 21 82 22 77 12 81 78 72 38 33 50 44 23 01 31 25 34 13 37 35 86 58 55 73 68 43 04 54 53 64 46 65 63 57 45 67 05 03 56 36 62 52 83 66 42 32 80 71 10 08 24 16 87 18 17 47 41 07 06 15 14 75 74 85 76 51 48 61 60 40 30 84 70 22 82 28 21 11 02 00 26 20 27 88 72 27 87 81 42 33 52 50 16 08 31 23 02 00 78 20 82 88 28 38 32 71 62 24 10 30 26 64 61 76 75 44 18 58 55 54 48 45 43 57 46 73 35 34 37 36 04 03 13 05 85 65 63 68 67 47 41 56 53 70 60 07 06 15 14 84 83 80 66 51 86 74 17 01 40 25 12 11 77 21 22 27 21 88 72 28 12 11 83 77 82 80 78 25 24 38 32 08 01 18 16 20 02 26 23 81 74 86 84 10 00 62 61 04 03 13 06 76 58 51 64 60 31 17 41 35 44 42 70 66 33 15 48 40 87 65 55 67 63 54 07 57 56 46 45 50 47 73 68 30 14 53 43 75 71 52 34 05 37 36 85 22 21 14 32 27 10 72 67 82 77 44 40 54 45 41 37 68 56 08 01 24 13 78 48 04 03 43 05 81 25 07 47 35 34 06 46 36 88 84 83 75 74 76 73 86 85 70 65 80 71 57 53 87 63 51 50 23 18 33 31 61 12 62 22 02 00 17 15 66 55 42 64 58 26 20 38 30 28 16 60 52 11 61 15 27 25 32 28 06 01 24 17 78 75 87 80 85 08 07 73 70 48 47 84 83 81 71 88 86 76 74 30 04 43 37 82 72 67 20 03 57 45 77 52 36 41 38 68 58 05 00 34 33 55 26 60 56 11 66 16 64 51 10 02 23 18 62 54 53 65 63 40 35 50 42 31 13 46 44 14 12 22 21 22 21 12 01 16 15 82 88 87 42 40 60 44 06 05 31 10 66 61 83 76 26 25 72 27 81 11 46 41 84 62 13 02 24 20 80 75 65 63 68 54 37 07 57 30 50 52 48 73 67 74 55 53 47 58 56 34 04 43 38 70 64 17 00 45 36 78 86 85 33 32 51 35 08 03 18 14 28 23 77 71";
pub const FIX_AIC_MODE2_VLC_BITS_HEX: &str = "05 05 05 05 03 06 06 08 08 08 08 06 04 07 07 09 09 09 09 07 07 07 07 07 08 08 08 08 08 08 08 08 09 09 0b 0b 0b 0b 09 09 09 09 09 0a 0a 0a 0a 0a 0a 0a 0a 0e 0e 0e 0e 0c 0d 0d 0f 0f 0e 0d 0c 0c 0c 0c 0b 0b 0d 0d 0d 0d 0b 0a 0a 0c 0c 0c 0c 0a 01 08 08 0a 0a 0a 0a 0a 0a 0a 0a 08 08 08 08 09 09 09 09 09 09 09 09 0d 0d 0d 0d 0b 0c 0c 0e 0e 0f 0f 0e 0c 0b 0b 0b 0b 0c 0c 0c 0c 0a 0c 0c 0c 0c 0c 0c 0c 0c 09 09 0b 0b 0b 0b 09 06 06 06 06 05 05 07 07 09 09 09 09 07 07 07 07 07 04 04 04 04 01 07 07 07 07 05 08 08 0a 0a 0a 0a 08 08 08 08 08 09 09 09 09 09 09 09 09 0c 0c 0c 0c 0a 0d 0d 0e 0e 0e 0e 0d 0d 0d 0d 0c 0c 0c 0c 0a 0a 0a 0a 0b 0b 0b 0b 09 0b 0b 0b 0b 0b 0b 0b 0b 05 05 05 05 04 04 06 06 08 08 08 08 08 08 08 08 06 06 06 06 01 09 09 0b 0b 0d 0d 0d 0d 0b 0b 0b 0b 0b 09 09 09 09 0a 0a 0a 0a 0a 0a 0a 0a 0c 0c 0c 0c 0a 0c 0c 0d 0d 0f 0f 0e 0d 0c 0c 0c 0c 0a 0a 0a 0a 07 07 09 09 09 09 07 08 08 08 08 06 08 08 08 08 08 08 08 08 05 05 07 07 07 07 05 04 04 06 06 06 06 04 01 07 07 07 07 05 09 09 09 09 09 09 09 09 0b 0b 0b 0b 0b 0b 0b 0b 0c 0c 0c 0c 0a 0d 0d 0d 0d 0d 0d 0d 0d 0c 0c 0e 0e 0f 0f 0f 0f 0c 09 09 0b 0b 0b 0b 09 07 07 07 07 05 05 05 05 04 04 08 08 08 08 06 08 08 0a 0a 0a 0a 0a 0a 0a 0a 08 08 08 08 04 01 02 02 07 07 07 07 05 0c 0c 0c 0c 0c 0c 0c 0c 0b 0b 0c 0c 0d 0d 0e 0e 0d 0a 0a 0a 0a 09 09 0b 0b 0b 0b 0b 0b 0b 0b 08 08 0a 0a 0a 0a 0a 0a 0a 0a 07 07 09 09 09 09 09 09 09 09 05 05 05 05 06 06 06 06 04 06 06 08 08 08 08 08 08 08 08 06 06 06 06 05 05 05 05 03 06 06 06 06 04 07 07 09 09 09 09 09 09 09 09 07 07 07 07 08 08 08 08 08 08 08 08 0b 0b 0d 0d 0d 0d 0b 0b 0b 0b 0b 0c 0c 0c 0c 0a 0c 0c 0f 0f 0f 0f 0d 0e 0e 0e 0e 0c 0c 0c 0c 09 09 0b 0b 0b 0b 09 08 08 0a 0a 0a 0a 0a 0a 0a 0a 01 05 05 09 09 09 09 07 0b 0b 0b 0b 09 0b 0b 0b 0b 0b 0b 0b 0b 09 09 09 09 07 07 07 07 03 04 04 08 08 08 08 06 0a 0a 0a 0a 0a 0a 0a 0a 0e 0e 0e 0e 0c 0d 0d 0e 0e 0d 0c 0c 0c 0c 0b 0b 0d 0d 0d 0d 0b 0a 0a 0c 0c 0c 0c 0a 08 08 08 08 06 06 06 06 01 02 02 05 05 07 07 07 07 05 03 06 06 06 06 04 08 08 0a 0a 0a 0a 0a 0a 0a 0a 08 08 08 08 09 09 09 09 09 09 09 09 0a 0a 0c 0c 0c 0c 0a 0a 0a 0a 0a 0b 0b 0b 0b 0b 0b 0b 0b 0c 0c 0e 0e 0e 0e 0c 0c 0c 0c 0c 0b 0b 0d 0d 0d 0d 0b 06 06 08 08 08 08 06 03 03 06 06 08 08 08 08 06 06 06 06 06 07 07 07 07 05 0a 0a 0a 0a 08 0a 0a 0a 0a 0a 0a 0a 0a 08 08 08 08 09 09 09 09 07 0d 0d 0d 0d 0b 0c 0c 0d 0d 0e 0e 0e 0e 0b 0b 0b 0b 0c 0c 0c 0c 0a 0c 0c 0c 0c 0c 0c 0c 0c 09 09 0b 0b 0b 0b 0b 0b 0b 0b 01 09 09 09 09 09 09 09 09 0b 0b 0b 0b 09 0b 0b 0b 0b 0b 0b 0b 0b 09 09 09 09 07 07 07 07 06 06 0a 0a 0a 0a 0a 0a 0a 0a 0c 0c 0c 0c 0c 0c 0c 0c 0d 0d 0d 0d 0b 0e 0e 0e 0e 0c 0d 0d 0d 0d 0a 0a 0a 0a 08 08 08 08 05 05 07 07 07 07 05 04 04 04 04 01 04 04 06 06 06 06 04 02 03 03 09 09 09 09 07 09 09 09 09 09 09 09 09 07 07 07 07 08 08 08 08 08 08 08 08 0a 0a 0a 0a 0a 0a 0a 0a 0b 0b 0b 0b 0b 0b 0b 0b 0c 0c 0e 0e 0e 0e 0c 0c 0c 0c 0c 0b 0b 0d 0d 0e 0e 0d 0b 08 08 0a 0a 0a 0a 08 05 05 05 05 05 05 09 09 09 09 07 09 09 0b 0b 0b 0b 0b 0b 0b 0b 09 09 09 09 07 07 07 07 03 04 04 08 08 08 08 06 0a 0a 0a 0a 0a 0a 0a 0a 0c 0c 0c 0c 0c 0c 0c 0c 0d 0d 0d 0d 0d 0d 0d 0d 0c 0c 0d 0d 0e 0e 0e 0e 0a 0a 0c 0c 0c 0c 0a 08 08 08 08 06 06 06 06 01 07 07 09 09 09 09 09 09 09 09 07 07 07 07 08 08 08 08 06 0a 0a 0a 0a 0a 0a 0a 0a 0b 0b 0b 0b 0b 0b 0b 0b 0c 0c 0c 0c 0c 0c 0c 0c 0d 0d 0d 0d 0b 0c 0c 0d 0d 0e 0e 0e 0e 08 08 0a 0a 0a 0a 0a 0a 0a 0a 05 05 07 07 07 07 05 04 04 06 06 06 06 04 01 06 06 06 06 04 09 09 09 09 09 09 09 09 0b 0b 0b 0b 09 0c 0c 0c 0c 0c 0c 0c 0c 0b 0b 0d 0d 0e 0e 0d 0d 0d 0d 0d 09 09 09 09 07 07 07 07 08 08 08 08 06 0a 0a 0a 0a 0a 0a 0a 0a 0a 0a 0a 0a 0a 0a 0a 0a 08 08 08 08 02 03 03 05 05 07 07 07 07 05 03 05 05 07 07 09 09 09 09 09 09 09 09 07 07 07 07 03 04 04 08 08 08 08 08 08 08 08 0b 0b 0b 0b 0b 0b 0b 0b 0c 0c 0e 0e 0e 0e 0c 0c 0c 0c 0c 0d 0d 0d 0d 0b 0d 0d 0d 0d 0d 0d 0d 0d 09 09 0b 0b 0b 0b 09 08 08 0a 0a 0a 0a 0a 0a 0a 0a 06 06 06 06 01 05 05 05 05 03 06 06 06 06 04 07 07 09 09 09 09 09 09 09 09 07 07 07 07 08 08 08 08 08 08 08 08 0b 0b 0b 0b 09 0b 0b 0b 0b 0b 0b 0b 0b 09 09 09 09 0a 0a 0a 0a 08 0c 0c 0d 0d 0e 0e 0e 0e 0c 0c 0c 0c 0b 0b 0d 0d 0d 0d 0b 0a 0a 0c 0c 0c 0c 0a 01 07 07 07 07 05 09 09 09 09 09 09 09 09 0a 0a 0a 0a 0a 0a 0a 0a 0b 0b 0d 0d 0d 0d 0b 0b 0b 0b 0b 0c 0c 0c 0c 0a 0d 0d 0e 0e 0f 0f 0f 0f 0d 0d 0d 0d 0c 0c 0c 0c 07 07 09 09 09 09 07 03 04 04 08 08 08 08 06 08 08 08 08 08 08 08 08 06 06 06 06 01 04 04 08 08 08 08 08 08 08 08 0d 0d 0e 0e 0d 0d 0d 0d 0d 0c 0c 0c 0c 0b 0b 0b 0b 0a 0a 0c 0c 0c 0c 0a 09 09 0b 0b 0b 0b 09 08 08 0a 0a 0a 0a 0a 0a 0a 0a 06 06 06 06 02 03 03 05 05 09 09 09 09 07 09 09 09 09 09 09 09 09 07 07 07 07 05 05 05 05 02 02 07 07 07 07 05 07 07 09 09 09 09 09 09 09 09 07 07 07 07 05 05 05 05 04 04 08 08 08 08 08 08 08 08 0b 0b 0c 0c 0d 0d 0e 0e 0f 0f 0e 0b 0b 0b 0b 0a 0a 0c 0c 0c 0c 0c 0c 0c 0c 09 09 0b 0b 0b 0b 09 08 08 0a 0a 0a 0a 0a 0a 0a 0a 06 06 06 06";
pub const FIX_AIC_MODE1_VLC_TABS_HEX: &str = "04 04 01 04 07 07 03 07 05 06 08 05 06 04 02 02 00 01 05 03 02 03 08 07 07 07 04 06 00 05 03 04 06 03 01 01 07 04 01 04 05 07 03 07 04 06 06 05 08 04 02 02 00 01 02 03 01 03 07 07 04 07 08 06 06 05 05 04 03 03 00 01 02 02 00 02 04 04 01 04 08 06 03 06 05 05 07 04 06 02 04 07 00 07 08 07 07 07 06 05 03 04 02 03 01 02 05 01 04 05 00 05 08 07 07 07 03 06 05 05 02 03 06 02 01 01 06 05 01 05 05 07 03 07 08 06 07 05 04 03 00 02 02 01 03 04 01 04 07 07 05 07 06 06 04 05 08 04 00 02 02 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 05 05 04 05 08 07 07 07 03 06 06 05 02 03 00 02 01 01 05 03 02 03 08 07 07 07 04 06 00 05 03 04 06 03 01 01 06 04 00 04 05 05 04 05 08 06 03 06 07 05 02 02 01 01 02 03 00 03 08 07 07 07 04 06 06 05 03 04 05 03 01 01 04 03 02 03 08 07 07 07 03 06 05 05 00 04 06 03 01 01 03 04 02 04 08 07 07 07 00 06 04 05 06 04 05 02 01 01 03 07 00 07 08 07 07 07 02 05 04 04 05 03 06 02 01 01 04 05 00 05 08 07 03 07 05 06 07 05 01 03 02 02 06 01 06 04 00 04 07 07 04 07 03 06 05 05 08 04 02 02 01 01 02 01 00 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 01 03 00 03 04 05 03 05 06 06 05 06 07 05 08 03 02 01 07 04 06 04 05 05 03 05 04 06 00 06 08 05 01 02 02 01 04 06 00 06 05 07 03 07 06 06 01 04 07 03 08 02 02 01 08 03 01 03 03 04 00 04 06 06 04 06 07 05 05 04 02 01 07 03 06 03 05 07 03 07 00 06 01 05 04 04 08 03 02 01 02 02 01 02 04 07 00 07 07 06 08 05 06 04 03 03 05 02 02 02 01 02 07 04 04 04 03 06 00 06 05 05 08 04 06 02 01 04 00 04 05 07 03 07 04 06 06 05 08 04 07 02 02 01 07 04 01 04 03 05 00 05 05 06 04 06 06 05 08 02 02 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 01 02 00 02 05 05 04 05 07 06 06 06 08 05 03 03 02 02 03 03 02 03 07 07 00 07 04 06 08 05 06 04 05 03 01 01 03 04 01 04 06 07 05 07 04 06 07 05 08 04 00 02 02 01 05 03 02 03 07 07 00 07 06 06 04 05 01 04 08 03 03 01 02 03 01 03 03 04 00 04 07 06 05 06 08 05 06 04 04 01 02 04 01 04 07 07 00 07 04 06 08 05 06 04 03 02 05 01 06 02 01 02 05 03 02 03 04 04 03 04 07 05 00 05 08 04 04 02 02 02 03 03 00 03 05 05 01 05 07 05 06 05 08 03 02 04 01 04 07 07 06 07 00 06 04 05 05 04 03 02 08 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 01 02 00 02 05 07 03 07 08 06 07 05 06 04 04 03 02 02 06 03 02 03 04 04 00 04 07 06 03 06 08 05 05 04 01 01 07 06 06 06 05 07 03 07 08 06 01 04 04 03 00 02 02 01 02 03 00 03 05 04 01 04 08 06 07 06 03 05 06 04 04 01 05 07 03 07 08 07 07 07 01 05 00 04 06 03 02 02 04 01 06 02 01 02 04 03 02 03 07 06 00 06 03 05 08 04 05 03 01 04 00 04 08 07 03 07 07 06 05 05 02 04 04 02 06 01 06 04 00 04 05 07 03 07 08 06 01 05 07 04 02 02 04 01 02 02 00 02 05 04 01 04 06 06 03 06 07 05 08 04 04 02 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 03 01 03 06 05 03 05 07 06 04 06 08 05 05 03 00 01 03 04 02 04 07 07 00 07 04 06 08 05 06 04 05 02 01 01 01 02 00 02 06 05 04 05 07 06 03 06 08 05 05 03 02 02 02 04 01 04 07 07 00 07 04 06 06 05 08 04 03 02 05 01 02 02 01 02 05 03 00 03 04 04 03 04 08 05 07 05 06 04 04 07 00 07 08 07 07 07 02 05 06 04 03 03 01 02 05 01 05 02 01 02 08 07 07 07 00 06 04 05 03 04 02 03 06 02 02 02 01 02 08 03 00 03 06 04 05 04 04 05 03 05 07 04 02 02 01 02 05 03 00 03 07 06 04 06 06 05 03 04 08 03 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 02 03 01 03 08 07 03 07 05 06 07 05 04 04 06 03 00 01 02 04 00 04 08 07 03 07 07 06 05 05 04 04 06 02 01 01 05 07 03 07 08 07 07 07 04 05 01 04 06 03 00 02 02 01 06 02 01 02 02 03 00 03 08 06 07 06 03 05 05 04 04 03 05 07 03 07 08 07 07 07 01 05 02 04 00 03 04 02 06 01 05 03 02 03 08 07 07 07 03 06 04 05 00 04 06 03 01 01 05 07 03 07 08 07 07 07 02 05 00 04 04 03 01 02 06 01 03 07 00 07 08 07 05 07 07 05 01 04 04 03 06 02 02 01 02 02 01 02 04 04 00 04 07 06 03 06 05 05 08 04 06 02 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 06 06 04 06 05 07 03 07 08 06 01 04 00 03 07 02 02 01 02 02 01 02 06 04 00 04 04 06 03 06 05 05 08 04 07 02 01 04 00 04 05 07 03 07 06 06 04 05 08 04 07 02 02 01 07 02 02 02 01 03 00 03 05 04 04 04 06 05 03 05 08 04 04 02 02 02 05 07 03 07 08 06 01 05 00 04 06 03 07 02 07 02 02 02 06 03 01 03 05 04 00 04 04 05 03 05 08 04 04 02 02 02 03 07 00 07 08 06 05 05 01 04 06 03 07 02 06 06 01 06 05 07 03 07 08 06 00 04 04 03 02 02 07 01 08 04 04 04 01 05 00 05 05 06 03 06 06 05 07 02 02 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 08 02 02 02 01 03 00 03 06 06 05 06 04 05 07 04 03 03 03 03 02 03 06 07 00 07 04 06 05 05 07 04 08 03 01 01 07 04 01 04 03 05 00 05 06 06 05 06 04 05 08 02 02 01 03 02 02 02 04 06 00 06 07 06 06 06 01 04 05 03 08 02 08 02 02 02 06 03 04 03 05 06 00 06 03 05 01 04 07 03 05 02 02 02 03 03 01 03 07 06 00 06 04 05 06 04 08 03 02 02 01 02 06 03 04 03 07 06 00 06 05 05 03 04 08 03 03 07 00 07 06 07 05 07 01 05 04 04 07 03 08 02 02 01 01 05 00 05 06 07 05 07 04 06 07 05 03 03 02 02 08 01 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00";
pub const FIX_PTYPE_VLC_TABS_HEX: &str = "ff 07 0b 07 03 06 08 05 09 04 02 03 01 02 00 01 ff 07 03 07 08 06 09 05 0b 04 00 03 02 02 01 01 09 03 08 03 03 04 01 04 ff 05 00 05 0b 04 02 01 03 02 02 02 ff 06 0b 06 01 05 00 04 08 03 09 02 ff 07 0b 07 01 06 00 05 03 04 09 03 08 02 02 01 ff 07 0b 07 01 06 00 05 03 04 08 03 09 02 02 01 ff 07 03 07 00 06 08 05 09 04 01 03 02 02 0b 01";
pub const FIX_BTYPE_VLC_TABS_HEX: &str = "04 02 00 02 ff 05 0a 05 07 04 01 03 05 02 ff 06 0a 06 07 05 00 04 04 03 05 02 01 01 ff 06 00 06 0a 05 01 04 07 03 05 02 04 01 04 03 01 03 ff 05 00 05 0a 04 07 03 05 01 ff 06 00 06 01 05 0a 04 04 03 05 02 07 01 ff 06 00 06 01 05 0a 04 04 03 07 02 05 01";
pub const FIX_BLOCK_NUM_TO_PTYPE_VLC_NUM_HEX: &str = "00 01 02 03 00 00 02 00 04 05 00 06";
pub const FIX_BLOCK_NUM_TO_BTYPE_VLC_NUM_HEX: &str = "00 01 00 00 02 03 00 05 00 00 04 00";
pub const FIX_RV40_STANDARD_WIDTHS: [i32; 8] = [160, 172, 240, 320, 352, 640, 704, 0];
pub const FIX_RV40_STANDARD_HEIGHTS: [i32; 12] = [120, 132, 144, 240, 288, 480, -8, -10, 180, 360, 576, 0];
pub const FIX_RV40_AIC_TABLE_INDEX: [u16; 20] = [0, 256, 512, 17, 273, 529, 1297, 1553, 34, 290, 546, 1826, 626, 551, 2082, 642, 552, 274, 278, 545];
pub const FIX_RV40_LUMA_DC_QUANT_HEX: &str = "00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 11 12 12 12 13 13 13 14 14 14 16 16 16 16 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 14 15 15 16 17 17 17 18 18 18 18";
pub const FIX_RV40_ALPHA_TAB_HEX: &str = "80 80 80 80 80 80 80 80 80 80 7a 60 4b 3b 2f 25 1d 17 12 0f 0d 0b 0a 09 08 07 06 05 04 03 02 01";
pub const FIX_RV40_BETA_TAB_HEX: &str = "00 00 00 00 00 00 00 00 03 03 03 04 04 04 06 06 06 07 08 08 09 09 0a 0a 0b 0b 0c 0d 0e 0f 10 11";
pub const FIX_RV40_FILTER_CLIP_TBL_HEX: &str = "00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 01 01 01 01 01 01 01 01 01 01 02 02 02 02 03 03 03 03 04 05 05 00 00 00 00 00 00 00 00 00 01 01 01 01 01 01 01 01 02 02 02 02 03 03 03 04 04 05 05 05 07 08 09";
pub const FIX_RV34_MB_MAX_SIZES: [u16; 6] = [47, 98, 395, 1583, 6335, 9215];
pub const FIX_RV34_MB_BITS_SIZES_HEX: &str = "06 07 09 0b 0d 0e";


use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{get_vlc2, VlcTable};
use rustmpeg_codecs_video::rv40::*;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

// ============================================================================
// Helpers
// ============================================================================

// AVPictureType (libavcodec/avcodec.h): NONE=0, I=1, P=2, B=3.  The module
// imports AV_PICTURE_TYPE_P from crate::h263_tables; the oracle spells the
// values out so it does not depend on that wiring.
const AV_PICTURE_TYPE_P: i32 = 2;
const AV_PICTURE_TYPE_B: i32 = 3;

fn hex_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for byte in s.split_whitespace() {
        out.push(u8::from_str_radix(byte, 16).unwrap_or_else(|e| panic!("bad hex {byte:?}: {e}")));
    }
    out
}

/// Deterministic LCG (Numerical Recipes) for the differential fixtures.
fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn lcg_byte(state: &mut u32) -> u8 {
    (lcg_next(state) >> 24) as u8
}

/// Encode `sym`'s codeword (from `vlc`) MSB-first into a zero-padded buffer.
/// Returns (buffer, code length in bits).
fn encode_symbol(vlc: &VlcTable, sym: i32) -> (Vec<u8>, i32) {
    let (code, len) = vlc.code_of(sym).unwrap_or_else(|| panic!("symbol {sym} not in table"));
    let mut buf = vec![0u8; (len as usize + 7) / 8 + 2];
    for b in 0..len as usize {
        let bit = (code >> (len as usize - 1 - b)) & 1;
        buf[b / 8] |= (bit as u8) << (7 - (b % 8));
    }
    (buf, len)
}

/// MSB-first bit writer for hand-built headers.
struct BitWriter {
    bits: Vec<u32>,
}
impl BitWriter {
    fn new() -> Self {
        Self { bits: Vec::new() }
    }
    fn push(&mut self, v: u32, n: u32) {
        for b in (0..n).rev() {
            self.bits.push((v >> b) & 1);
        }
    }
    /// Append `sym`'s codeword from `vlc` (MSB-first).
    fn push_vlc(&mut self, vlc: &VlcTable, sym: i32) {
        let (code, len) = vlc.code_of(sym).unwrap_or_else(|| panic!("symbol {sym} not in table"));
        self.push(code, len as u32);
    }
    fn finish(self) -> Vec<u8> {
        let mut out = vec![0u8; (self.bits.len() + 7) / 8 + 2];
        for (i, &b) in self.bits.iter().enumerate() {
            out[i / 8] |= (b as u8) << (7 - (i % 8));
        }
        out
    }
}

// ============================================================================
// 1. Table transcription differential
// ============================================================================

#[test]
fn tables_match_c_headers() {
    // rv40vlc2.h
    assert_eq!(
        hex_bytes(FIX_RV40_AIC_TOP_VLC_TAB_HEX),
        RV40_AIC_TOP_VLC_TAB
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        hex_bytes(FIX_AIC_MODE2_VLC_SYMS_HEX),
        AIC_MODE2_VLC_SYMS
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        hex_bytes(FIX_AIC_MODE2_VLC_BITS_HEX),
        AIC_MODE2_VLC_BITS
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        hex_bytes(FIX_AIC_MODE1_VLC_TABS_HEX),
        AIC_MODE1_VLC_TABS
            .iter()
            .flat_map(|t| t.iter().flat_map(|r| r.iter().copied()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        hex_bytes(FIX_PTYPE_VLC_TABS_HEX),
        PTYPE_VLC_TABS
            .iter()
            .flat_map(|t| t.iter().flat_map(|r| r.iter().copied()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        hex_bytes(FIX_BTYPE_VLC_TABS_HEX),
        BTYPE_VLC_TABS
            .iter()
            .flat_map(|t| t.iter().flat_map(|r| r.iter().copied()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        hex_bytes(FIX_BLOCK_NUM_TO_PTYPE_VLC_NUM_HEX),
        BLOCK_NUM_TO_PTYPE_VLC_NUM.to_vec()
    );
    assert_eq!(
        hex_bytes(FIX_BLOCK_NUM_TO_BTYPE_VLC_NUM_HEX),
        BLOCK_NUM_TO_BTYPE_VLC_NUM.to_vec()
    );

    // rv40data.h
    assert_eq!(FIX_RV40_STANDARD_WIDTHS.to_vec(), RV40_STANDARD_WIDTHS.to_vec());
    assert_eq!(FIX_RV40_STANDARD_HEIGHTS.to_vec(), RV40_STANDARD_HEIGHTS.to_vec());
    assert_eq!(
        FIX_RV40_AIC_TABLE_INDEX.to_vec(),
        RV40_AIC_TABLE_INDEX.to_vec()
    );
    assert_eq!(
        hex_bytes(FIX_RV40_LUMA_DC_QUANT_HEX),
        RV40_LUMA_DC_QUANT
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<_>>()
    );
    assert_eq!(hex_bytes(FIX_RV40_ALPHA_TAB_HEX), RV40_ALPHA_TAB.to_vec());
    assert_eq!(hex_bytes(FIX_RV40_BETA_TAB_HEX), RV40_BETA_TAB.to_vec());
    assert_eq!(
        hex_bytes(FIX_RV40_FILTER_CLIP_TBL_HEX),
        RV40_FILTER_CLIP_TBL
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<_>>()
    );

    // rv34data.h
    assert_eq!(FIX_RV34_MB_MAX_SIZES.to_vec(), RV34_MB_MAX_SIZES.to_vec());
    assert_eq!(
        hex_bytes(FIX_RV34_MB_BITS_SIZES_HEX),
        RV34_MB_BITS_SIZES.to_vec()
    );

    // defines
    assert_eq!(AIC_TOP_BITS, 7);
    assert_eq!(AIC_TOP_SIZE, 16);
    assert_eq!(AIC_MODE2_NUM, 20);
    assert_eq!(AIC_MODE2_SIZE, 81);
    assert_eq!(AIC_MODE2_BITS, 9);
    assert_eq!(AIC_MODE1_NUM, 90);
    assert_eq!(AIC_MODE1_SIZE, 9);
    assert_eq!(AIC_MODE1_BITS, 7);
    assert_eq!(PBTYPE_ESCAPE, 0xFF);
    assert_eq!(NUM_PTYPE_VLCS, 7);
    assert_eq!(PTYPE_VLC_SIZE, 8);
    assert_eq!(PTYPE_VLC_BITS, 7);
    assert_eq!(NUM_BTYPE_VLCS, 6);
    assert_eq!(BTYPE_VLC_SIZE, 7);
    assert_eq!(BTYPE_VLC_BITS, 6);
    assert_eq!(MODE2_PATTERNS_NUM, 20);
    assert_eq!(MB_TYPE_SEPARATE_DC, 0x0100_0000);
    assert_eq!(RV34_MB_TYPES, 12);
}

// ============================================================================
// 2. VLC construction: build, pool size, round-trip
// ============================================================================

#[test]
fn vlc_tables_build_pool_size_and_roundtrip() {
    let t = rv40_init_tables();

    // The C tables are packed into one VLCElem aic_top_vlc[23590] pool.
    let mut total = t.aic_top.table_size() as usize;
    for (i, tab) in t.aic_mode1.iter().enumerate() {
        match tab {
            Some(v) => {
                assert_ne!(i % 10, 9, "every tenth mode1 table is empty");
                total += v.table_size() as usize;
            }
            None => assert_eq!(i % 10, 9, "empty mode1 table"),
        }
    }
    for v in &t.aic_mode2 {
        total += v.table_size() as usize;
    }
    for v in &t.ptype {
        total += v.table_size() as usize;
    }
    for v in &t.btype {
        total += v.table_size() as usize;
    }
    assert_eq!(total, AIC_TOP_VLC_POOL_SIZE, "packed VLC pool size");

    // Round-trip every codeword of every table.
    roundtrip(&t.aic_top, 1, "aic_top");
    for (i, tab) in t.aic_mode1.iter().enumerate() {
        if let Some(v) = tab {
            roundtrip(v, 1, &format!("aic_mode1[{i}]"));
        }
    }
    for (i, v) in t.aic_mode2.iter().enumerate() {
        roundtrip(v, 2, &format!("aic_mode2[{i}]"));
    }
    for (i, v) in t.ptype.iter().enumerate() {
        roundtrip(v, 1, &format!("ptype[{i}]"));
    }
    for (i, v) in t.btype.iter().enumerate() {
        roundtrip(v, 1, &format!("btype[{i}]"));
    }
}

/// Encode each entry's codeword MSB-first and decode it back.
fn roundtrip(vlc: &VlcTable, max_depth: i32, name: &str) {
    for e in vlc.entries() {
        let len = e.len;
        assert!(len > 0, "{name}: entry len");
        let nbytes = (len as usize + 7) / 8 + 2;
        let mut buf = vec![0u8; nbytes];
        for b in 0..len as usize {
            let bit = (e.code >> (len as usize - 1 - b)) & 1;
            buf[b / 8] |= (bit as u8) << (7 - (b % 8));
        }
        let mut gb = GetBitContext::init_get_bits(&buf);
        let got = get_vlc2(vlc, &mut gb, max_depth);
        assert_eq!(
            got, e.sym,
            "{name}: symbol mismatch code={:#x} len={len}",
            e.code
        );
        assert_eq!(gb.get_bits_count(), len, "{name}: bit consumption");
    }
}

// ============================================================================
// 3. get_dimension / rv40_parse_picture_size
// ============================================================================

#[test]
fn get_dimension_golden() {
    // Standard width index 3 = 320, height index 3 = 240: bits 011 011.
    let mut gb = GetBitContext::init_get_bits(&[0x6C, 0x00]);
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_WIDTHS), Ok(320));
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_HEIGHTS), Ok(240));

    // Escaped negative height: index 6 (-8) + bit 0 -> dim[8] = 180.
    // bits: 000 (w idx 0 = 160) 110 (h idx 6) 0 (bit)
    let mut gb = GetBitContext::init_get_bits(&[0x18, 0x00]);
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_WIDTHS), Ok(160));
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_HEIGHTS), Ok(180));

    // Escaped negative height: index 7 (-10) + bit 1 -> dim[11] = 0.
    // bits: 011 (w idx 3 = 320) 111 (h idx 7) 1 (bit)
    let mut gb = GetBitContext::init_get_bits(&[0x7E, 0x00]);
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_WIDTHS), Ok(320));
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_HEIGHTS), Ok(0));

    // Escaped width: index 7 = 0 -> escape path, 0xFF 0x01 -> (255<<2)+4 = 1024.
    // bits: 111 (w idx 7) 11111111 00000001
    let mut gb = GetBitContext::init_get_bits(&[0xFF, 0xE0, 0x20]);
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_WIDTHS), Ok(1024));

    // Escaped width 0x00 -> 0 (valid escape, single byte).
    let mut gb = GetBitContext::init_get_bits(&[0xE0, 0x00]);
    assert_eq!(get_dimension(&mut gb, &RV40_STANDARD_WIDTHS), Ok(0));

    // Out of bits in the escape path -> AVERROR_INVALIDDATA.
    let mut gb = GetBitContext::init_get_bits(&[0xE0]);
    assert_eq!(
        get_dimension(&mut gb, &RV40_STANDARD_WIDTHS),
        Err(AVERROR_INVALIDDATA)
    );
}

#[test]
fn parse_picture_size_golden() {
    // 320x240: width idx 3 (011), height idx 3 (011) -> 0x6C 0x00.
    let mut gb = GetBitContext::init_get_bits(&[0x6C, 0x00]);
    let mut w = 0;
    let mut h = 0;
    rv40_parse_picture_size(&mut gb, &mut w, &mut h);
    assert_eq!((w, h), (320, 240));

    // Failure assigns AVERROR_INVALIDDATA to w/h (C behaviour).
    let mut gb = GetBitContext::init_get_bits(&[0xE0]);
    let mut w = 0;
    let mut h = 0;
    rv40_parse_picture_size(&mut gb, &mut w, &mut h);
    assert_eq!(w, AVERROR_INVALIDDATA);
}

// ============================================================================
// 4. ff_rv34_get_start_offset
// ============================================================================

#[test]
fn start_offset_golden() {
    // mb_size - 1 <= 0x2F (47) -> 6 bits; ... <= 0x62 -> 7; <= 0x18B -> 9;
    // <= 0x62F -> 11; <= 0x18BF -> 13; else 14.
    let cases: &[(i32, i32)] = &[
        (1, 6),
        (48, 6),
        (49, 7),
        (99, 7),
        (100, 9),
        (396, 9),
        (397, 11),
        (1584, 11),
        (1585, 13),
        (6336, 13),
        (6337, 14),
        (9216, 14),
        (100000, 14),
    ];
    for &(mb_size, bits) in cases {
        // Fill the bitstream with 1s so the decoded offset is (1<<bits)-1.
        let mut gb = GetBitContext::init_get_bits(&[0xFF; 2]);
        let got = ff_rv34_get_start_offset(&mut gb, mb_size);
        assert_eq!(got, (1 << bits) - 1, "mb_size={mb_size}");
        assert_eq!(gb.get_bits_count(), bits, "mb_size={mb_size}");
    }
}

// ============================================================================
// 5. rv40_parse_slice_header
// ============================================================================

#[test]
fn parse_slice_header_golden() {
    // Intra slice (type 0), quant 5, vlc_set 1, pts 0x1234, no size bit
    // (type 0 -> picture size always parsed), 320x240, start offset.
    let mut bw = BitWriter::new();
    bw.push(0, 1); // first bit 0
    bw.push(0, 2); // type 0
    bw.push(5, 5); // quant
    bw.push(0, 2); // 2-bit check
    bw.push(1, 2); // vlc_set
    bw.push(0, 1); // skip bit
    bw.push(0x1234, 13); // pts
    bw.push(3, 3); // width idx 3 = 320
    bw.push(3, 3); // height idx 3 = 240
    bw.push(0, 11); // start offset (300 MBs -> 11 bits)
    let data = bw.finish();
    let mut r = Rv34DecContext::default();
    r.s.width = 320;
    r.s.height = 240;
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    let ret = rv40_parse_slice_header(&mut r, &mut gb, &mut si);
    assert_eq!(ret, 0);
    assert_eq!(si.type_, 0);
    assert_eq!(si.quant, 5);
    assert_eq!(si.vlc_set, 1);
    assert_eq!(si.pts, 0x1234);
    assert_eq!(si.width, 320);
    assert_eq!(si.height, 240);
    assert_eq!(si.start, 0);

    // P slice (type 2) with size bit 1 -> picture size NOT parsed.
    let mut bw = BitWriter::new();
    bw.push(0, 1);
    bw.push(2, 2);
    bw.push(7, 5);
    bw.push(0, 2);
    bw.push(3, 2);
    bw.push(1, 1);
    bw.push(0x1FFF, 13);
    bw.push(1, 1); // size bit 1 -> keep s->width/height
    bw.push(0, 13); // start offset (176x144 = 11x9 = 99 MBs -> 13 bits? 99-1=98 <= 0x62F -> 11)
    let data = bw.finish();
    let mut r = Rv34DecContext::default();
    r.s.width = 176;
    r.s.height = 144;
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    let ret = rv40_parse_slice_header(&mut r, &mut gb, &mut si);
    assert_eq!(ret, 0);
    assert_eq!(si.type_, 2);
    assert_eq!(si.width, 176);
    assert_eq!(si.height, 144);

    // B slice (type 3), size bit 0 -> size parsed (160x120).
    let mut bw = BitWriter::new();
    bw.push(0, 1);
    bw.push(3, 2);
    bw.push(1, 5);
    bw.push(0, 2);
    bw.push(0, 2);
    bw.push(0, 1);
    bw.push(0, 13);
    bw.push(0, 1); // size bit 0 -> parse
    bw.push(0, 3); // width idx 0 = 160
    bw.push(0, 3); // height idx 0 = 120
    bw.push(0, 6); // start offset (10x8=80 MBs -> 80-1=79 > 0x2F -> 7 bits; use 6 spare)
    let data = bw.finish();
    let mut r = Rv34DecContext::default();
    r.s.width = 160;
    r.s.height = 120;
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    let ret = rv40_parse_slice_header(&mut r, &mut gb, &mut si);
    assert_eq!(ret, 0);
    assert_eq!(si.type_, 3);
    assert_eq!(si.width, 160);
    assert_eq!(si.height, 120);

    // type 1 is remapped to 0.
    let mut bw = BitWriter::new();
    bw.push(0, 1);
    bw.push(1, 2);
    bw.push(0, 5);
    bw.push(0, 2);
    bw.push(0, 2);
    bw.push(0, 1);
    bw.push(0, 13);
    bw.push(3, 3);
    bw.push(3, 3);
    bw.push(0, 11);
    let data = bw.finish();
    let mut r = Rv34DecContext::default();
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    let ret = rv40_parse_slice_header(&mut r, &mut gb, &mut si);
    assert_eq!(ret, 0);
    assert_eq!(si.type_, 0);

    // Error: first bit set.
    let mut bw = BitWriter::new();
    bw.push(1, 1);
    let data = bw.finish();
    let mut r = Rv34DecContext::default();
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    assert_eq!(
        rv40_parse_slice_header(&mut r, &mut gb, &mut si),
        AVERROR_INVALIDDATA
    );

    // Error: 2-bit check != 0.
    let mut bw = BitWriter::new();
    bw.push(0, 1);
    bw.push(0, 2);
    bw.push(0, 5);
    bw.push(1, 2);
    let data = bw.finish();
    let mut r = Rv34DecContext::default();
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    assert_eq!(
        rv40_parse_slice_header(&mut r, &mut gb, &mut si),
        AVERROR_INVALIDDATA
    );

    // Error: picture size fails av_image_check_size (width 0 via escaped 0).
    let mut bw = BitWriter::new();
    bw.push(0, 1);
    bw.push(0, 2);
    bw.push(0, 5);
    bw.push(0, 2);
    bw.push(0, 2);
    bw.push(0, 1);
    bw.push(0, 13);
    bw.push(7, 3); // width idx 7 -> 0 -> escape
    bw.push(0, 8); // escape byte 0x00 -> width 0
    bw.push(0, 3); // height idx 0 = 120
    let data = bw.finish();
    let mut r = Rv34DecContext::default();
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    let ret = rv40_parse_slice_header(&mut r, &mut gb, &mut si);
    // av_image_check_size returns AVERROR(EINVAL), propagated verbatim.
    assert_eq!(ret, EINVAL, "zero width rejected");
}

// ============================================================================
// 6. av_image_check_size
// ============================================================================

/// AVERROR(EINVAL) — what `av_image_check_size` returns (libavutil/imgutils.c
/// uses `AVERROR(EINVAL)`, not the AVERROR_INVALIDDATA tag).
const EINVAL: i32 = -22;

#[test]
fn image_check_size_golden() {
    assert_eq!(av_image_check_size(0, 0), EINVAL);
    assert_eq!(av_image_check_size(0, 1), EINVAL);
    assert_eq!(av_image_check_size(1, 0), EINVAL);
    assert_eq!(av_image_check_size(1, 1), 0);
    assert_eq!(av_image_check_size(160, 120), 0);
    assert_eq!(av_image_check_size(1920, 1080), 0);
    assert_eq!(av_image_check_size(65535, 65535), EINVAL);
    // w > INT32_MAX
    assert_eq!(av_image_check_size(0x8000_0000, 1), EINVAL);
    assert_eq!(av_image_check_size(1, 0x8000_0000), EINVAL);
    // stride*(h+128) >= INT_MAX: w = 0x10000000 -> stride = 8w+1024 ~ 2^31
    assert_eq!(av_image_check_size(0x1000_0000, 1), EINVAL);
    // stride boundary: 8192x8192 valid (553M < INT_MAX), 16384x16384 invalid
    assert_eq!(av_image_check_size(8192, 8192), 0);
    assert_eq!(av_image_check_size(16384, 16384), EINVAL);
    assert_eq!(av_image_check_size(46341, 1), 0);
    assert_eq!(av_image_check_size(1, 46341), 0);
}

// ============================================================================
// 7. rv40_decode_intra_types
// ============================================================================

fn intra_types_run(
    first_slice_line: bool,
    data: &[u8],
    hist: &[i8],
    stride: usize,
) -> (Vec<i8>, i32) {
    let mut r = Rv34DecContext::default();
    r.s.first_slice_line = i32::from(first_slice_line);
    r.intra_types_stride = stride as i32;
    let mut gb = GetBitContext::init_get_bits(data);
    let mut buf = hist.to_vec();
    let ret = rv40_decode_intra_types(&r, &mut gb, &mut buf, stride);
    assert_eq!(ret, 0);
    (buf, gb.get_bits_count())
}

#[test]
fn decode_intra_types_golden() {
    let stride = 8usize; // mb_width*4+4 for mb_width=1
    let tables = rv40_init_tables();

    // First slice line, row 0: top VLC symbol 0 (code 0 len 1) -> pattern 0
    // -> 0,0,0,0.  Rows 1..3 always use the prediction path (only i == 0
    // takes the top VLC), so check row 0 and that the top VLC consumed its
    // code; the full-row differential lives in `decode_intra_types_differential`.
    let (buf, len) = encode_symbol(&tables.aic_top, 0);
    let (out, bits) = intra_types_run(true, &buf, &[-1i8; 64], stride);
    assert_eq!(&out[stride..stride + 4], &[0, 0, 0, 0]);
    assert!(bits >= len, "top VLC must consume its code");

    // Top VLC symbol 15 -> pattern 15 -> 2,2,2,2.
    let (buf, len) = encode_symbol(&tables.aic_top, 15);
    let (out, bits) = intra_types_run(true, &buf, &[-1i8; 64], stride);
    assert_eq!(&out[stride..stride + 4], &[2, 2, 2, 2]);
    assert!(bits >= len);

    // Top VLC symbol 5 -> pattern 5 -> (5>>2)&2=0, (5>>1)&2=2, 5&2=0, (5<<1)&2=2.
    let (buf, len) = encode_symbol(&tables.aic_top, 5);
    let (out, bits) = intra_types_run(true, &buf, &[-1i8; 64], stride);
    assert_eq!(&out[stride..stride + 4], &[0, 2, 0, 2]);
    assert!(bits >= len);

    // Non-first-slice-line, history row above all 0 -> pattern 0x000 ->
    // mode2[0]; syms[0] = 0x0600 (first 0 | second 6<<8), AV_WN16 writes
    // bytes [0, 6].  Row 0 is fully determined by this one pair decode;
    // rows 1..3 are covered by the differential.
    let mut hist = vec![-1i8; 64];
    for v in hist.iter_mut().take(stride) {
        *v = 0;
    }
    let (buf, len) = encode_symbol(&tables.aic_mode2[0], 0x0600);
    let (out, bits) = intra_types_run(false, &buf, &hist, stride);
    assert_eq!(&out[stride..stride + 2], &[0, 6]);
    assert!(bits >= len);
}

/// Independent transcription of rv40.c `rv40_decode_intra_types` (uses the
/// module's round-trip-validated VLC tables; the logic is independently
/// written).  Returns the consumed bit count.
fn o_decode_intra_types(
    first_slice_line: bool,
    gb: &mut GetBitContext,
    buf: &mut [i8],
    dst: usize,
    stride: usize,
    tables: &Rv40VlcTables,
) -> i32 {
    for i in 0..4 {
        if i == 0 && first_slice_line {
            let pattern = get_vlc2(&tables.aic_top, gb, 1);
            buf[dst] = ((pattern >> 2) & 2) as i8;
            buf[dst + 1] = ((pattern >> 1) & 2) as i8;
            buf[dst + 2] = (pattern & 2) as i8;
            buf[dst + 3] = ((pattern << 1) & 2) as i8;
            continue;
        }
        let mut ptr = dst + i * stride;
        let mut j = 0;
        while j < 4 {
            let a = i32::from(buf[ptr - stride + 1]);
            let b = i32::from(buf[ptr - stride]);
            let c = i32::from(buf[ptr - 1]);
            let pattern = a + b * (1 << 4) + c * (1 << 8);
            let mut k = 0;
            while k < MODE2_PATTERNS_NUM {
                if pattern == i32::from(RV40_AIC_TABLE_INDEX[k]) {
                    break;
                }
                k += 1;
            }
            if j < 3 && k < MODE2_PATTERNS_NUM {
                let val = get_vlc2(&tables.aic_mode2[k], gb, 2);
                let bytes = (val as u16).to_ne_bytes();
                buf[ptr] = bytes[0] as i8;
                buf[ptr + 1] = bytes[1] as i8;
                ptr += 2;
                j += 1;
            } else {
                let v = if b != -1 && c != -1 {
                    get_vlc2(
                        tables.aic_mode1[(b + c * 10) as usize]
                            .as_ref()
                            .expect("aic_mode1 entry"),
                        gb,
                        1,
                    )
                } else {
                    let mut v = 0;
                    match c {
                        -1 => {
                            if b < 2 {
                                v = gb.get_bits1() as i32 ^ 1;
                            }
                        }
                        0 | 2 => {
                            v = (gb.get_bits1() as i32 ^ 1) << 1;
                        }
                        _ => {}
                    }
                    v
                };
                buf[ptr] = v as i8;
                ptr += 1;
            }
            j += 1;
        }
    }
    0
}

#[test]
fn decode_intra_types_differential() {
    let tables = rv40_init_tables();
    let stride = 8usize;
    // Random histories (values -1..=8) and random bitstreams; both decoders
    // must produce identical buffers and bit counts.
    for seed in 0..200u32 {
        let mut st = seed.wrapping_mul(2654435761) | 1;
        let first_slice_line = lcg_next(&mut st) & 1 != 0;
        let mut hist = vec![0i8; 64];
        for v in hist.iter_mut() {
            // Valid intra types: -1 (unavailable) and 0..=8.
            *v = match lcg_next(&mut st) % 10 {
                0 => -1,
                n => (n - 1) as i8,
            };
        }
        // Keep the history in the valid intra-type range but include -1.
        let nbytes = 24;
        let mut data = vec![0u8; nbytes];
        for b in data.iter_mut() {
            *b = lcg_byte(&mut st);
        }
        let mut r = Rv34DecContext::default();
        r.s.first_slice_line = i32::from(first_slice_line);
        r.intra_types_stride = stride as i32;
        let mut gb1 = GetBitContext::init_get_bits(&data);
        let mut out1 = hist.clone();
        let ret = rv40_decode_intra_types(&r, &mut gb1, &mut out1, stride);
        assert_eq!(ret, 0);
        let bits1 = gb1.get_bits_count();

        let mut gb2 = GetBitContext::init_get_bits(&data);
        let mut out2 = hist.clone();
        let ret2 = o_decode_intra_types(
            first_slice_line,
            &mut gb2,
            &mut out2,
            stride,
            stride,
            &tables,
        );
        assert_eq!(ret2, 0);
        let bits2 = gb2.get_bits_count();
        assert_eq!(out1, out2, "seed {seed}: buffer mismatch");
        assert_eq!(bits1, bits2, "seed {seed}: bit count mismatch");
    }
}

// ============================================================================
// 8. rv40_decode_mb_info
// ============================================================================

fn mb_info_run(
    pict_type: i32,
    mb_skip_run: i32,
    avail: [u32; 12],
    mb_type: &[i32],
    mb_x: i32,
    mb_y: i32,
    mb_stride: i32,
    mb_num: i32,
    data: &[u8],
) -> (i32, i32, i32) {
    let mut r = Rv34DecContext::default();
    r.s.pict_type = pict_type;
    r.s.mb_x = mb_x;
    r.s.mb_y = mb_y;
    r.s.mb_stride = mb_stride;
    r.s.mb_num = mb_num;
    r.mb_skip_run = mb_skip_run;
    r.avail_cache = avail;
    r.mb_type = mb_type.to_vec();
    let gb = GetBitContext::init_get_bits(data);
    r.gb = gb.clone_ctx();
    let ret = rv40_decode_mb_info(&mut r);
    (ret, r.mb_skip_run, r.gb.get_bits_count())
}

#[test]
fn decode_mb_info_golden() {
    let tables = rv40_init_tables();

    // P frame, no neighbours, skip_run 0 -> interleaved ue(0) = '1' (1 bit),
    // run 1 -> 0; ptype_vlc[0] symbol 0.
    let (_, plen) = tables.ptype[0].code_of(0).unwrap();
    let mut bw = BitWriter::new();
    bw.push(1, 1); // ue(0)
    bw.push_vlc(&tables.ptype[0], 0);
    let data = bw.finish();
    let (ret, run, bits) = mb_info_run(
        AV_PICTURE_TYPE_P,
        0,
        [0; 12],
        &[0i32; 16],
        0,
        0,
        4,
        16,
        &data,
    );
    assert_eq!(ret, 0);
    assert_eq!(run, 0);
    assert_eq!(bits, 1 + plen);

    // P frame, skip run 2 -> RV34_MB_SKIP, run 1, no bits consumed.
    let (ret, run, bits) = mb_info_run(
        AV_PICTURE_TYPE_P,
        2,
        [0; 12],
        &[0i32; 16],
        0,
        0,
        4,
        16,
        &[0x00],
    );
    assert_eq!(ret, RV34_MB_SKIP);
    assert_eq!(run, 1);
    assert_eq!(bits, 0);

    // Overshoot: mb_num 0 -> any golomb run >= 1 > 0 -> -1.
    let (ret, _run, _bits) = mb_info_run(
        AV_PICTURE_TYPE_P,
        0,
        [0; 12],
        &[0i32; 16],
        0,
        0,
        4,
        0,
        &[0x80],
    );
    assert_eq!(ret, -1);

    // B frame, no neighbours -> btype_vlc[0] symbol 0.
    let (_, blen) = tables.btype[0].code_of(0).unwrap();
    let mut bw = BitWriter::new();
    bw.push(1, 1); // ue(0)
    bw.push_vlc(&tables.btype[0], 0);
    let data = bw.finish();
    let (ret, _run, bits) = mb_info_run(
        AV_PICTURE_TYPE_B,
        0,
        [0; 12],
        &[0i32; 16],
        0,
        0,
        4,
        16,
        &data,
    );
    assert_eq!(ret, 0);
    assert_eq!(bits, 1 + blen);

    // P frame escape: ptype_vlc[0] symbol 0xFF (ESC), then the dquant ptype
    // read (symbol 0).
    let (_, elen) = tables.ptype[0].code_of(0xFF).unwrap();
    let (_, zlen) = tables.ptype[0].code_of(0).unwrap();
    let mut bw = BitWriter::new();
    bw.push(1, 1); // ue(0)
    bw.push_vlc(&tables.ptype[0], 0xFF);
    bw.push_vlc(&tables.ptype[0], 0);
    let data = bw.finish();
    let (ret, _run, bits) = mb_info_run(
        AV_PICTURE_TYPE_P,
        0,
        [0; 12],
        &[0i32; 16],
        0,
        0,
        4,
        16,
        &data,
    );
    assert_eq!(ret, 0);
    assert_eq!(bits, 1 + elen + zlen);

    // Neighbour majority vote: mb_x=1, mb_y=1, mb_stride=4 -> mb_pos 5.
    // top = mb_type[1], left = mb_type[4], top-right = mb_type[2],
    // top-left = mb_type[0]; all 2 (P_16x16) -> prev_type 2 -> ptype_vlc[2].
    let mut avail = [0u32; 12];
    avail[2] = 1;
    avail[5] = 1;
    avail[4] = 1;
    avail[1] = 1;
    let mut mb_type = vec![0i32; 16];
    for &i in &[0usize, 1, 2, 4] {
        mb_type[i] = 2;
    }
    let mut bw = BitWriter::new();
    bw.push(1, 1); // ue(0)
    bw.push_vlc(&tables.ptype[2], 2);
    let data = bw.finish();
    let (_, mlen) = tables.ptype[2].code_of(2).unwrap();
    let (ret, _run, bits) = mb_info_run(
        AV_PICTURE_TYPE_P,
        0,
        avail,
        &mb_type,
        1,
        1,
        4,
        16,
        &data,
    );
    assert_eq!(ret, 2);
    assert_eq!(bits, 1 + mlen);
}

// ============================================================================
// 9. Independent loop-filter oracle (literal C transcription)
// ============================================================================

// ============================================================================
// 9. Independent loop-filter oracle (literal C transcription)
//
// Literal transcriptions of libavcodec/rv40.c `rv40_loop_filter` /
// `rv40_adaptive_loop_filter` and libavcodec/rv40dsp.c
// `rv40_{weak,strong}_loop_filter` / `rv40_loop_filter_strength`
// (release/9.1).  No code is shared with the module under test; the data
// tables below are independent copies so a wrong-table wiring is caught.
// ============================================================================

const O_MASK_CUR: u32 = 0x0001;
const O_MASK_RIGHT: u32 = 0x0008;
const O_MASK_BOTTOM: u32 = 0x0010;
const O_MASK_TOP: u32 = 0x1000;
const O_MASK_Y_TOP_ROW: i32 = 0x000F;
const O_MASK_Y_LAST_ROW: i32 = 0xF000;
const O_MASK_Y_LEFT_COL: i32 = 0x1111;
const O_MASK_Y_RIGHT_COL: i32 = 0x8888;
const O_MASK_C_TOP_ROW: i32 = 0x0003;
const O_MASK_C_LAST_ROW: i32 = 0x000C;
const O_MASK_C_LEFT_COL: i32 = 0x0005;
const O_MASK_C_RIGHT_COL: i32 = 0x000A;

const O_POS_CUR: usize = 0;
const O_POS_TOP: usize = 1;
const O_POS_LEFT: usize = 2;
const O_POS_BOTTOM: usize = 3;

const O_NOX: [i32; 4] = [0, 0, -1, 0];
const O_NOY: [i32; 4] = [0, -1, 0, 1];

// Independent copies of rv40data.h / rv40dsp.c tables.
const O_ALPHA: [u8; 32] = [
    128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 122, 96, 75, 59, 47, 37, 29, 23, 18, 15, 13,
    11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
];
const O_BETA: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 4, 4, 4, 6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 13, 14,
    15, 16, 17,
];
const O_CLIP: [[u8; 32]; 3] = [
    [0; 32],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4,
        5, 5,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 7,
        8, 9,
    ],
];
const O_DITHER_L: [u8; 16] = [
    0x40, 0x50, 0x20, 0x60, 0x30, 0x50, 0x40, 0x30, 0x50, 0x40, 0x50, 0x30, 0x60, 0x20, 0x50,
    0x40,
];
const O_DITHER_R: [u8; 16] = [
    0x40, 0x30, 0x60, 0x20, 0x50, 0x30, 0x30, 0x40, 0x40, 0x40, 0x50, 0x30, 0x20, 0x60, 0x30,
    0x40,
];

/// `ff_crop_tab + MAX_NEG_CROP` (independent copy).
fn o_crop(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

fn o_clip_symm(a: i32, b: i32) -> i32 {
    a.clamp(-b, b)
}

#[inline]
fn o_get(buf: &[u8], off: isize) -> i32 {
    i32::from(buf[off as usize])
}
#[inline]
fn o_set(buf: &mut [u8], off: isize, v: u8) {
    buf[off as usize] = v;
}

/// rv40dsp.c `rv40_weak_loop_filter` (independent transcription).
#[allow(clippy::too_many_arguments)]
fn o_weak_loop_filter(
    buf: &mut [u8],
    src: isize,
    step: isize,
    stride: isize,
    filter_p1: i32,
    filter_q1: i32,
    alpha: i32,
    beta: i32,
    lim_p0q0: i32,
    lim_q1: i32,
    lim_p1: i32,
) {
    for i in 0..4 {
        let row = src + i as isize * stride;
        let diff_p1p0 = o_get(buf, row - 2 * step) - o_get(buf, row - step);
        let diff_q1q0 = o_get(buf, row + step) - o_get(buf, row);
        let diff_p1p2 = o_get(buf, row - 2 * step) - o_get(buf, row - 3 * step);
        let diff_q1q2 = o_get(buf, row + step) - o_get(buf, row + 2 * step);

        let mut t = o_get(buf, row) - o_get(buf, row - step);
        if t == 0 {
            continue;
        }

        let u = (alpha * t.abs()) >> 7;
        if u > 3 - i32::from(filter_p1 != 0 && filter_q1 != 0) {
            continue;
        }

        t *= 1 << 2;
        if filter_p1 != 0 && filter_q1 != 0 {
            t += o_get(buf, row - 2 * step) - o_get(buf, row + step);
        }

        let diff = o_clip_symm((t + 4) >> 3, lim_p0q0);
        let idx = row - step;
        o_set(buf, idx, o_crop(o_get(buf, idx) + diff));
        o_set(buf, row, o_crop(o_get(buf, row) - diff));

        if filter_p1 != 0 && diff_p1p2.abs() <= beta {
            let t = (diff_p1p0 + diff_p1p2 - diff) >> 1;
            let idx = row - 2 * step;
            o_set(buf, idx, o_crop(o_get(buf, idx) - o_clip_symm(t, lim_p1)));
        }

        if filter_q1 != 0 && diff_q1q2.abs() <= beta {
            let t = (diff_q1q0 + diff_q1q2 + diff) >> 1;
            let idx = row + step;
            o_set(buf, idx, o_crop(o_get(buf, idx) - o_clip_symm(t, lim_q1)));
        }
    }
}

/// rv40dsp.c `rv40_strong_loop_filter` (independent transcription).
#[allow(clippy::too_many_arguments)]
fn o_strong_loop_filter(
    buf: &mut [u8],
    src: isize,
    step: isize,
    stride: isize,
    alpha: i32,
    lims: i32,
    dmode: i32,
    chroma: i32,
) {
    for i in 0..4 {
        let row = src + i as isize * stride;
        let t = o_get(buf, row) - o_get(buf, row - step);
        if t == 0 {
            continue;
        }

        let sflag = (alpha * t.abs()) >> 7;
        if sflag > 1 {
            continue;
        }

        let mut p0 = (25 * o_get(buf, row - 3 * step)
            + 26 * o_get(buf, row - 2 * step)
            + 26 * o_get(buf, row - step)
            + 26 * o_get(buf, row)
            + 25 * o_get(buf, row + step)
            + i32::from(O_DITHER_L[(dmode + i) as usize]))
            >> 7;

        let mut q0 = (25 * o_get(buf, row - 2 * step)
            + 26 * o_get(buf, row - step)
            + 26 * o_get(buf, row)
            + 26 * o_get(buf, row + step)
            + 25 * o_get(buf, row + 2 * step)
            + i32::from(O_DITHER_R[(dmode + i) as usize]))
            >> 7;

        if sflag != 0 {
            p0 = {
                let lo = o_get(buf, row - step) - lims;
                let hi = o_get(buf, row - step) + lims;
                p0.clamp(lo, hi)
            };
            q0 = {
                let lo = o_get(buf, row) - lims;
                let hi = o_get(buf, row) + lims;
                q0.clamp(lo, hi)
            };
        }

        let mut p1 = (25 * o_get(buf, row - 4 * step)
            + 26 * o_get(buf, row - 3 * step)
            + 26 * o_get(buf, row - 2 * step)
            + 26 * p0
            + 25 * o_get(buf, row)
            + i32::from(O_DITHER_L[(dmode + i) as usize]))
            >> 7;

        let mut q1 = (25 * o_get(buf, row - step)
            + 26 * q0
            + 26 * o_get(buf, row + step)
            + 26 * o_get(buf, row + 2 * step)
            + 25 * o_get(buf, row + 3 * step)
            + i32::from(O_DITHER_R[(dmode + i) as usize]))
            >> 7;

        if sflag != 0 {
            p1 = {
                let lo = o_get(buf, row - 2 * step) - lims;
                let hi = o_get(buf, row - 2 * step) + lims;
                p1.clamp(lo, hi)
            };
            q1 = {
                let lo = o_get(buf, row + step) - lims;
                let hi = o_get(buf, row + step) + lims;
                q1.clamp(lo, hi)
            };
        }

        o_set(buf, row - 2 * step, p1 as u8);
        o_set(buf, row - step, p0 as u8);
        o_set(buf, row, q0 as u8);
        o_set(buf, row + step, q1 as u8);

        if chroma == 0 {
            let v = (25 * o_get(buf, row - step)
                + 26 * o_get(buf, row - 2 * step)
                + 51 * o_get(buf, row - 3 * step)
                + 26 * o_get(buf, row - 4 * step)
                + 64)
                >> 7;
            o_set(buf, row - 3 * step, v as u8);
            let v = (25 * o_get(buf, row)
                + 26 * o_get(buf, row + step)
                + 51 * o_get(buf, row + 2 * step)
                + 26 * o_get(buf, row + 3 * step)
                + 64)
                >> 7;
            o_set(buf, row + 2 * step, v as u8);
        }
    }
}

/// rv40dsp.c `rv40_loop_filter_strength` (independent transcription).
#[allow(clippy::too_many_arguments)]
fn o_loop_filter_strength(
    buf: &[u8],
    src: isize,
    step: isize,
    stride: isize,
    beta: i32,
    beta2: i32,
    edge: i32,
    p1: &mut i32,
    q1: &mut i32,
) -> i32 {
    let mut sum_p1p0 = 0i32;
    let mut sum_q1q0 = 0i32;
    let mut sum_p1p2 = 0i32;
    let mut sum_q1q2 = 0i32;

    for i in 0..4 {
        let row = src + i as isize * stride;
        sum_p1p0 += o_get(buf, row - 2 * step) - o_get(buf, row - step);
        sum_q1q0 += o_get(buf, row + step) - o_get(buf, row);
    }

    *p1 = i32::from(sum_p1p0.abs() < (beta << 2));
    *q1 = i32::from(sum_q1q0.abs() < (beta << 2));

    if *p1 == 0 && *q1 == 0 {
        return 0;
    }
    if edge == 0 {
        return 0;
    }

    for i in 0..4 {
        let row = src + i as isize * stride;
        sum_p1p2 += o_get(buf, row - 2 * step) - o_get(buf, row - 3 * step);
        sum_q1q2 += o_get(buf, row + step) - o_get(buf, row + 2 * step);
    }

    let strong0 = *p1 != 0 && sum_p1p2.abs() < beta2;
    let strong1 = *q1 != 0 && sum_q1q2.abs() < beta2;
    i32::from(strong0 && strong1)
}

/// rv40.c `rv40_adaptive_loop_filter` (independent transcription).
#[allow(clippy::too_many_arguments)]
fn o_adaptive_loop_filter(
    buf: &mut [u8],
    src: isize,
    stride: isize,
    dmode: i32,
    lim_q1: i32,
    lim_p1: i32,
    alpha: i32,
    beta: i32,
    beta2: i32,
    chroma: i32,
    edge: i32,
    dir: i32,
) {
    let mut filter_p1 = 0i32;
    let mut filter_q1 = 0i32;
    let strong = if dir == 0 {
        o_loop_filter_strength(buf, src, stride, 1, beta, beta2, edge, &mut filter_p1, &mut filter_q1)
    } else {
        o_loop_filter_strength(buf, src, 1, stride, beta, beta2, edge, &mut filter_p1, &mut filter_q1)
    };
    let lims = filter_p1 + filter_q1 + ((lim_q1 + lim_p1) >> 1) + 1;
    if strong != 0 {
        if dir == 0 {
            o_strong_loop_filter(buf, src, stride, 1, alpha, lims, dmode, chroma);
        } else {
            o_strong_loop_filter(buf, src, 1, stride, alpha, lims, dmode, chroma);
        }
    } else if filter_p1 != 0 && filter_q1 != 0 {
        if dir == 0 {
            o_weak_loop_filter(buf, src, stride, 1, 1, 1, alpha, beta, lims, lim_q1, lim_p1);
        } else {
            o_weak_loop_filter(buf, src, 1, stride, 1, 1, alpha, beta, lims, lim_q1, lim_p1);
        }
    } else if filter_p1 != 0 || filter_q1 != 0 {
        if dir == 0 {
            o_weak_loop_filter(
                buf, src, stride, 1, filter_p1, filter_q1, alpha, beta, lims >> 1, lim_q1 >> 1,
                lim_p1 >> 1,
            );
        } else {
            o_weak_loop_filter(
                buf, src, 1, stride, filter_p1, filter_q1, alpha, beta, lims >> 1, lim_q1 >> 1,
                lim_p1 >> 1,
            );
        }
    }
}

/// Oracle input: the same data rv40_loop_filter reads from RV34DecContext.
struct OracleLf {
    mb_width: i32,
    mb_height: i32,
    mb_stride: i32,
    width: i32,
    height: i32,
    linesize: isize,
    uvlinesize: isize,
    row: i32,
    mb_type: Vec<u32>,
    qscale: Vec<i8>,
    cbp_luma: Vec<u16>,
    cbp_chroma: Vec<u8>,
    deblock_coefs: Vec<u16>,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    y_off: usize,
    u_off: usize,
    v_off: usize,
}

/// rv40.c `rv40_loop_filter` (independent transcription).
fn o_loop_filter(c: &mut OracleLf) {
    let row = c.row;
    let mb_stride = c.mb_stride;
    let mb_width = c.mb_width;
    let mb_height = c.mb_height;
    let linesize = c.linesize;
    let uvlinesize = c.uvlinesize;

    let mut mb_pos = row * mb_stride;
    for _ in 0..mb_width {
        let mbtype = c.mb_type[mb_pos as usize] as i32;
        if (mbtype & 7) != 0 || (mbtype & 0x0100_0000) != 0 {
            c.cbp_luma[mb_pos as usize] = 0xFFFF;
            c.deblock_coefs[mb_pos as usize] = 0xFFFF;
        }
        if (mbtype & 7) != 0 {
            c.cbp_chroma[mb_pos as usize] = 0xFF;
        }
        mb_pos += 1;
    }

    mb_pos = row * mb_stride;
    for mb_x in 0..mb_width {
        let q = i32::from(c.qscale[mb_pos as usize]);
        let alpha = i32::from(O_ALPHA[q as usize]);
        let beta = i32::from(O_BETA[q as usize]);
        let mut beta_y = beta * 3;
        let beta_c = beta * 3;
        if c.width.wrapping_mul(c.height) <= 176 * 144 {
            beta_y += beta;
        }

        let avail = [1i32, row, mb_x, i32::from(row < mb_height - 1)];
        let mut mbtype = [0i32; 4];
        let mut mb_strong = [0i32; 4];
        let mut clip = [0i32; 4];
        let mut cbp = [0i32; 4];
        let mut uvcbp = [[0i32; 2]; 4];
        let mut mvmasks = [0u32; 4];

        for i in 0..4 {
            if avail[i] != 0 {
                let pos = mb_pos + O_NOX[i] + O_NOY[i] * mb_stride;
                mvmasks[i] = u32::from(c.deblock_coefs[pos as usize]);
                mbtype[i] = c.mb_type[pos as usize] as i32;
                cbp[i] = i32::from(c.cbp_luma[pos as usize]);
                uvcbp[i][0] = i32::from(c.cbp_chroma[pos as usize] & 0xF);
                uvcbp[i][1] = i32::from(c.cbp_chroma[pos as usize] >> 4);
            } else {
                mvmasks[i] = 0;
                mbtype[i] = mbtype[0];
                cbp[i] = 0;
                uvcbp[i][0] = 0;
                uvcbp[i][1] = 0;
            }
            mb_strong[i] = i32::from((mbtype[i] & 7) != 0 || (mbtype[i] & 0x0100_0000) != 0);
            clip[i] = i32::from(O_CLIP[(mb_strong[i] + 1) as usize][q as usize]);
        }

        let y_to_deblock = mvmasks[O_POS_CUR] | (mvmasks[O_POS_BOTTOM] << 16);
        let mut y_h_deblock = y_to_deblock as i32
            | ((cbp[O_POS_CUR] << 4) & !O_MASK_Y_TOP_ROW)
            | ((cbp[O_POS_TOP] & O_MASK_Y_LAST_ROW) >> 12);
        let mut y_v_deblock = y_to_deblock as i32
            | ((cbp[O_POS_CUR] << 1) & !O_MASK_Y_LEFT_COL)
            | ((cbp[O_POS_LEFT] & O_MASK_Y_RIGHT_COL) >> 3);
        if mb_x == 0 {
            y_v_deblock &= !O_MASK_Y_LEFT_COL;
        }
        if row == 0 {
            y_h_deblock &= !O_MASK_Y_TOP_ROW;
        }
        if row == mb_height - 1 || (mb_strong[O_POS_CUR] | mb_strong[O_POS_BOTTOM]) != 0 {
            y_h_deblock &= !(O_MASK_Y_TOP_ROW << 16);
        }

        let mut c_to_deblock = [0i32; 2];
        let mut c_v_deblock = [0i32; 2];
        let mut c_h_deblock = [0i32; 2];
        for i in 0..2 {
            c_to_deblock[i] = (uvcbp[O_POS_BOTTOM][i] << 4) | uvcbp[O_POS_CUR][i];
            c_v_deblock[i] = c_to_deblock[i]
                | ((uvcbp[O_POS_CUR][i] << 1) & !O_MASK_C_LEFT_COL)
                | ((uvcbp[O_POS_LEFT][i] & O_MASK_C_RIGHT_COL) >> 1);
            c_h_deblock[i] = c_to_deblock[i]
                | ((uvcbp[O_POS_TOP][i] & O_MASK_C_LAST_ROW) >> 2)
                | (uvcbp[O_POS_CUR][i] << 2);
            if mb_x == 0 {
                c_v_deblock[i] &= !O_MASK_C_LEFT_COL;
            }
            if row == 0 {
                c_h_deblock[i] &= !O_MASK_C_TOP_ROW;
            }
            if row == mb_height - 1 || (mb_strong[O_POS_CUR] | mb_strong[O_POS_BOTTOM]) != 0 {
                c_h_deblock[i] &= !(O_MASK_C_TOP_ROW << 4);
            }
        }

        for j in (0..16i32).step_by(4) {
            let y_row = c.y_off as isize
                + (mb_x as isize) * 16
                + (row as isize * 16 + j as isize) * linesize;
            for i in 0..4i32 {
                let y = y_row + i as isize * 4;
                let ij = i + j;
                let clip_cur = if (y_to_deblock & (O_MASK_CUR << ij)) != 0 {
                    clip[O_POS_CUR]
                } else {
                    0
                };
                let dither = if j != 0 { ij } else { i * 4 };

                if (y_h_deblock & ((O_MASK_BOTTOM as i32) << ij)) != 0 {
                    let lim = if (y_to_deblock & (O_MASK_BOTTOM << ij)) != 0 {
                        clip[O_POS_CUR]
                    } else {
                        0
                    };
                    o_adaptive_loop_filter(
                        &mut c.y,
                        y + 4 * linesize,
                        linesize,
                        dither,
                        lim,
                        clip_cur,
                        alpha,
                        beta,
                        beta_y,
                        0,
                        0,
                        0,
                    );
                }
                if (y_v_deblock & ((O_MASK_CUR as i32) << ij)) != 0
                    && (i != 0 || (mb_strong[O_POS_CUR] | mb_strong[O_POS_LEFT]) == 0)
                {
                    let clip_left = if i == 0 {
                        if (mvmasks[O_POS_LEFT] & (O_MASK_RIGHT << j)) != 0 {
                            clip[O_POS_LEFT]
                        } else {
                            0
                        }
                    } else if (y_to_deblock & (O_MASK_CUR << (ij - 1))) != 0 {
                        clip[O_POS_CUR]
                    } else {
                        0
                    };
                    o_adaptive_loop_filter(
                        &mut c.y,
                        y,
                        linesize,
                        dither,
                        clip_cur,
                        clip_left,
                        alpha,
                        beta,
                        beta_y,
                        0,
                        0,
                        1,
                    );
                }
                if j == 0
                    && (y_h_deblock & ((O_MASK_CUR as i32) << i)) != 0
                    && (mb_strong[O_POS_CUR] | mb_strong[O_POS_TOP]) != 0
                {
                    let clip_top = if (mvmasks[O_POS_TOP] & (O_MASK_TOP << i)) != 0 {
                        clip[O_POS_TOP]
                    } else {
                        0
                    };
                    o_adaptive_loop_filter(
                        &mut c.y,
                        y,
                        linesize,
                        dither,
                        clip_cur,
                        clip_top,
                        alpha,
                        beta,
                        beta_y,
                        0,
                        1,
                        0,
                    );
                }
                if (y_v_deblock & ((O_MASK_CUR as i32) << ij)) != 0
                    && i == 0
                    && (mb_strong[O_POS_CUR] | mb_strong[O_POS_LEFT]) != 0
                {
                    let clip_left = if (mvmasks[O_POS_LEFT] & (O_MASK_RIGHT << j)) != 0 {
                        clip[O_POS_LEFT]
                    } else {
                        0
                    };
                    o_adaptive_loop_filter(
                        &mut c.y,
                        y,
                        linesize,
                        dither,
                        clip_cur,
                        clip_left,
                        alpha,
                        beta,
                        beta_y,
                        0,
                        1,
                        1,
                    );
                }
            }
        }

        for k in 0..2usize {
            let c_off = if k == 0 { c.u_off } else { c.v_off } as isize;
            let plane = if k == 0 { &mut c.u } else { &mut c.v };
            for j in 0..2i32 {
                let c_row = c_off
                    + (mb_x as isize) * 8
                    + (row as isize * 8 + j as isize * 4) * uvlinesize;
                for i in 0..2i32 {
                    let cc = c_row + i as isize * 4;
                    let ij = i + j * 2;
                    let clip_cur = if (c_to_deblock[k] & ((O_MASK_CUR as i32) << ij)) != 0 {
                        clip[O_POS_CUR]
                    } else {
                        0
                    };
                    if (c_h_deblock[k] & ((O_MASK_CUR as i32) << (ij + 2))) != 0 {
                        let clip_bot = if (c_to_deblock[k] & ((O_MASK_CUR as i32) << (ij + 2))) != 0 {
                            clip[O_POS_CUR]
                        } else {
                            0
                        };
                        o_adaptive_loop_filter(
                            plane,
                            cc + 4 * uvlinesize,
                            uvlinesize,
                            i * 8,
                            clip_bot,
                            clip_cur,
                            alpha,
                            beta,
                            beta_c,
                            1,
                            0,
                            0,
                        );
                    }
                    if (c_v_deblock[k] & ((O_MASK_CUR as i32) << ij)) != 0
                        && (i != 0 || (mb_strong[O_POS_CUR] | mb_strong[O_POS_LEFT]) == 0)
                    {
                        let clip_left = if i == 0 {
                            if (uvcbp[O_POS_LEFT][k] & ((O_MASK_CUR as i32) << (2 * j + 1))) != 0 {
                                clip[O_POS_LEFT]
                            } else {
                                0
                            }
                        } else if (c_to_deblock[k] & ((O_MASK_CUR as i32) << (ij - 1))) != 0 {
                            clip[O_POS_CUR]
                        } else {
                            0
                        };
                        o_adaptive_loop_filter(
                            plane,
                            cc,
                            uvlinesize,
                            j * 8,
                            clip_cur,
                            clip_left,
                            alpha,
                            beta,
                            beta_c,
                            1,
                            0,
                            1,
                        );
                    }
                    if j == 0
                        && (c_h_deblock[k] & ((O_MASK_CUR as i32) << ij)) != 0
                        && (mb_strong[O_POS_CUR] | mb_strong[O_POS_TOP]) != 0
                    {
                        let clip_top = if (uvcbp[O_POS_TOP][k] & ((O_MASK_CUR as i32) << (ij + 2))) != 0
                        {
                            clip[O_POS_TOP]
                        } else {
                            0
                        };
                        o_adaptive_loop_filter(
                            plane,
                            cc,
                            uvlinesize,
                            i * 8,
                            clip_cur,
                            clip_top,
                            alpha,
                            beta,
                            beta_c,
                            1,
                            1,
                            0,
                        );
                    }
                    if (c_v_deblock[k] & ((O_MASK_CUR as i32) << ij)) != 0
                        && i == 0
                        && (mb_strong[O_POS_CUR] | mb_strong[O_POS_LEFT]) != 0
                    {
                        let clip_left = if (uvcbp[O_POS_LEFT][k] & ((O_MASK_CUR as i32) << (2 * j + 1)))
                            != 0
                        {
                            clip[O_POS_LEFT]
                        } else {
                            0
                        };
                        o_adaptive_loop_filter(
                            plane,
                            cc,
                            uvlinesize,
                            j * 8,
                            clip_cur,
                            clip_left,
                            alpha,
                            beta,
                            beta_c,
                            1,
                            1,
                            1,
                        );
                    }
                }
            }
        }
        mb_pos += 1;
    }
}

/// Build the module-side context and run `rv40_loop_filter`, then run the
/// independent oracle on identical inputs and compare all three planes.
fn loop_filter_differential_case(
    tag: &str,
    seed: u32,
    mb_width: i32,
    mb_height: i32,
    row: i32,
    width: i32,
    height: i32,
    fill: u32,
) {
    let mut st = seed | 1;
    let mb_stride = mb_width + 1;
    let edge = 16usize;
    let ls = width as usize + 2 * edge;
    let uvs = width as usize / 2 + 2 * edge;
    let ylen = ls * (height as usize + 2 * edge);
    let uvlen = uvs * (height as usize / 2 + 2 * edge);
    let mut y = vec![0u8; ylen];
    let mut u = vec![0u8; uvlen];
    let mut v = vec![0u8; uvlen];
    match fill {
        0 => {
            for b in &mut y {
                *b = lcg_byte(&mut st);
            }
            for b in &mut u {
                *b = lcg_byte(&mut st);
            }
            for b in &mut v {
                *b = lcg_byte(&mut st);
            }
        }
        1 => {
            y.fill(0);
            u.fill(0);
            v.fill(0);
        }
        2 => {
            y.fill(0xFF);
            u.fill(0xFF);
            v.fill(0xFF);
        }
        _ => {
            for (i, b) in y.iter_mut().enumerate() {
                *b = (i * 37 + 11) as u8;
            }
            for (i, b) in u.iter_mut().enumerate() {
                *b = (i * 13 + 7) as u8;
            }
            for (i, b) in v.iter_mut().enumerate() {
                *b = (i * 29 + 3) as u8;
            }
        }
    }

    let nmb = (mb_stride * mb_height) as usize;
    let mut mb_type = vec![0u32; nmb];
    let mut qscale = vec![0i8; nmb];
    let mut cbp_luma = vec![0u16; nmb];
    let mut cbp_chroma = vec![0u8; nmb];
    let mut deblock_coefs = vec![0u16; nmb];
    for i in 0..nmb {
        let r = lcg_next(&mut st) % 8;
        mb_type[i] = match r {
            0 => MB_TYPE_INTRA as u32,
            1 => (MB_TYPE_INTRA16X16 | MB_TYPE_SEPARATE_DC) as u32,
            2 => MB_TYPE_16X16 as u32,
            3 => MB_TYPE_SKIP as u32,
            4 => MB_TYPE_16X8 as u32,
            5 => MB_TYPE_8X16 as u32,
            6 => MB_TYPE_8X8 as u32,
            _ => 0,
        };
        qscale[i] = (lcg_next(&mut st) % 32) as i8;
        cbp_luma[i] = lcg_next(&mut st) as u16;
        cbp_chroma[i] = lcg_next(&mut st) as u8;
        deblock_coefs[i] = lcg_next(&mut st) as u16;
    }

    // Independent oracle.
    let mut o = OracleLf {
        mb_width,
        mb_height,
        mb_stride,
        width,
        height,
        linesize: ls as isize,
        uvlinesize: uvs as isize,
        row,
        mb_type: mb_type.clone(),
        qscale: qscale.clone(),
        cbp_luma: cbp_luma.clone(),
        cbp_chroma: cbp_chroma.clone(),
        deblock_coefs: deblock_coefs.clone(),
        y: y.clone(),
        u: u.clone(),
        v: v.clone(),
        y_off: edge * ls + edge,
        u_off: edge * uvs + edge,
        v_off: edge * uvs + edge,
    };
    o_loop_filter(&mut o);

    // Module under test.
    let mut r = Rv34DecContext::default();
    r.s.width = width;
    r.s.height = height;
    r.s.mb_width = mb_width;
    r.s.mb_height = mb_height;
    r.s.mb_stride = mb_stride;
    r.s.mb_num = mb_width * mb_height;
    r.s.linesize = ls as isize;
    r.s.uvlinesize = uvs as isize;
    r.s.cur_pic.data[0] = y;
    r.s.cur_pic.data[1] = u;
    r.s.cur_pic.data[2] = v;
    r.s.cur_pic.data_offset[0] = edge * ls + edge;
    r.s.cur_pic.data_offset[1] = edge * uvs + edge;
    r.s.cur_pic.data_offset[2] = edge * uvs + edge;
    r.s.cur_pic.mb_type = mb_type;
    r.s.cur_pic.qscale_table = qscale;
    r.cbp_luma = cbp_luma;
    r.cbp_chroma = cbp_chroma;
    r.deblock_coefs = deblock_coefs;
    rv40_loop_filter(&mut r, row);

    let (my, mu, mv) = (
        r.s.cur_pic.data[0].clone(),
        r.s.cur_pic.data[1].clone(),
        r.s.cur_pic.data[2].clone(),
    );
    assert_eq!(my, o.y, "{tag}: luma mismatch");
    assert_eq!(mu, o.u, "{tag}: chroma U mismatch");
    assert_eq!(mv, o.v, "{tag}: chroma V mismatch");
    // The first pass mutates the CBP tables; both sides must agree.
    assert_eq!(r.cbp_luma, o.cbp_luma, "{tag}: cbp_luma");
    assert_eq!(r.cbp_chroma, o.cbp_chroma, "{tag}: cbp_chroma");
    assert_eq!(r.deblock_coefs, o.deblock_coefs, "{tag}: deblock_coefs");
}

#[test]
fn loop_filter_differential() {
    // Deterministic edge cases: single MB, all fill patterns, every row.
    for (fill, name) in [(0u32, "random"), (1, "zero"), (2, "ones"), (3, "gradient")] {
        for row in 0..2 {
            loop_filter_differential_case(
                &format!("1x2-{name}-row{row}"),
                0x1234_5678,
                1,
                2,
                row,
                16,
                32,
                fill,
            );
        }
    }
    // 176x144 boundary (width*height == 176*144 -> betaY += beta).
    for row in 0..9 {
        loop_filter_differential_case("176x144", 0xABCD_1234, 11, 9, row, 176, 144, 0);
    }
    // Just above the boundary (betaY stays beta*3).
    loop_filter_differential_case("192x160", 0xABCD_1234, 12, 10, 3, 192, 160, 0);
    // Larger frame, several rows, all qscale values exercised by the LCG.
    for row in 0..6 {
        loop_filter_differential_case("320x240", 0xDEAD_BEEF, 20, 15, row, 320, 240, 0);
    }
    // Odd macroblock counts / strides.
    loop_filter_differential_case("3x1", 0x0102_0304, 3, 1, 0, 48, 16, 0);
    loop_filter_differential_case("5x3", 0x0102_0304, 5, 3, 2, 80, 48, 0);
    // Exhaustive qscale sweep on a 2x2 frame (qscale 0..=31 in every MB).
    for q in 0..32i32 {
        let mut st = 0x5555_5555u32 | 1;
        let mb_width = 2;
        let mb_height = 2;
        let row = 1;
        let width = 32;
        let height = 32;
        let mb_stride = mb_width + 1;
        let edge = 16usize;
        let ls = width as usize + 2 * edge;
        let uvs = width as usize / 2 + 2 * edge;
        let ylen = ls * (height as usize + 2 * edge);
        let uvlen = uvs * (height as usize / 2 + 2 * edge);
        let mut y = vec![0u8; ylen];
        let mut u = vec![0u8; uvlen];
        let mut v = vec![0u8; uvlen];
        for b in &mut y {
            *b = lcg_byte(&mut st);
        }
        for b in &mut u {
            *b = lcg_byte(&mut st);
        }
        for b in &mut v {
            *b = lcg_byte(&mut st);
        }
        let nmb = (mb_stride * mb_height) as usize;
        let mb_type = vec![MB_TYPE_INTRA as u32; nmb];
        let mut qscale = vec![0i8; nmb];
        let mut cbp_luma = vec![0u16; nmb];
        let mut cbp_chroma = vec![0u8; nmb];
        let mut deblock_coefs = vec![0u16; nmb];
        for i in 0..nmb {
            qscale[i] = q as i8;
            cbp_luma[i] = 0xFFFF;
            cbp_chroma[i] = 0xFF;
            deblock_coefs[i] = 0xFFFF;
        }
        let mut o = OracleLf {
            mb_width,
            mb_height,
            mb_stride,
            width,
            height,
            linesize: ls as isize,
            uvlinesize: uvs as isize,
            row,
            mb_type: mb_type.clone(),
            qscale: qscale.clone(),
            cbp_luma: cbp_luma.clone(),
            cbp_chroma: cbp_chroma.clone(),
            deblock_coefs: deblock_coefs.clone(),
            y: y.clone(),
            u: u.clone(),
            v: v.clone(),
            y_off: edge * ls + edge,
            u_off: edge * uvs + edge,
            v_off: edge * uvs + edge,
        };
        o_loop_filter(&mut o);
        let mut r = Rv34DecContext::default();
        r.s.width = width;
        r.s.height = height;
        r.s.mb_width = mb_width;
        r.s.mb_height = mb_height;
        r.s.mb_stride = mb_stride;
        r.s.mb_num = mb_width * mb_height;
        r.s.linesize = ls as isize;
        r.s.uvlinesize = uvs as isize;
        r.s.cur_pic.data[0] = y;
        r.s.cur_pic.data[1] = u;
        r.s.cur_pic.data[2] = v;
        r.s.cur_pic.data_offset[0] = edge * ls + edge;
        r.s.cur_pic.data_offset[1] = edge * uvs + edge;
        r.s.cur_pic.data_offset[2] = edge * uvs + edge;
        r.s.cur_pic.mb_type = mb_type;
        r.s.cur_pic.qscale_table = qscale;
        r.cbp_luma = cbp_luma;
        r.cbp_chroma = cbp_chroma;
        r.deblock_coefs = deblock_coefs;
        rv40_loop_filter(&mut r, row);
        assert_eq!(
            r.s.cur_pic.data[0], o.y,
            "qscale {q}: luma mismatch"
        );
        assert_eq!(r.s.cur_pic.data[1], o.u, "qscale {q}: chroma U");
        assert_eq!(r.s.cur_pic.data[2], o.v, "qscale {q}: chroma V");
    }
}


// ============================================================================
// 10. rv40_decode_init wiring
// ============================================================================

#[test]
fn rv40_decode_init_wiring() {
    let mut r = Rv34DecContext::default();
    let ret = rv40_decode_init(&mut r);
    assert_eq!(ret, 0);
    assert_eq!(r.rv30, 0);
    // The four C function pointers are wired.
    assert!(r.parse_slice_header.is_some());
    assert!(r.decode_intra_types.is_some());
    assert!(r.decode_mb_info.is_some());
    assert!(r.loop_filter.is_some());
    // luma_dc_quant_i/p point at the two rv40_luma_dc_quant rows.
    assert_eq!(r.luma_dc_quant_i, &RV40_LUMA_DC_QUANT[0]);
    assert_eq!(r.luma_dc_quant_p, &RV40_LUMA_DC_QUANT[1]);
    // The DSP context carries the six loop-filter kernels.
    assert_eq!(
        r.rdsp.rv40_weak_loop_filter,
        [rv40_h_weak_loop_filter, rv40_v_weak_loop_filter]
    );
    assert_eq!(
        r.rdsp.rv40_strong_loop_filter,
        [rv40_h_strong_loop_filter, rv40_v_strong_loop_filter]
    );
    assert_eq!(
        r.rdsp.rv40_loop_filter_strength,
        [rv40_h_loop_filter_strength, rv40_v_loop_filter_strength]
    );

    // Call through the wired parse_slice_header pointer: 320x240 intra.
    let mut bw = BitWriter::new();
    bw.push(0, 1);
    bw.push(0, 2);
    bw.push(5, 5);
    bw.push(0, 2);
    bw.push(1, 2);
    bw.push(0, 1);
    bw.push(0x1234, 13);
    bw.push(3, 3);
    bw.push(3, 3);
    bw.push(0, 11);
    let data = bw.finish();
    r.s.width = 320;
    r.s.height = 240;
    let mut gb = GetBitContext::init_get_bits(&data);
    let mut si = SliceInfo::default();
    let f = r.parse_slice_header.unwrap();
    assert_eq!(f(&mut r, &mut gb, &mut si), 0);
    assert_eq!((si.width, si.height, si.quant), (320, 240, 5));

    // Call through the wired loop_filter pointer (1 MB row, all intra).
    let edge = 16usize;
    let ls = 16 + 2 * edge;
    let uvs = 8 + 2 * edge;
    let mut r = Rv34DecContext::default();
    rv40_decode_init(&mut r);
    r.s.width = 16;
    r.s.height = 16;
    r.s.mb_width = 1;
    r.s.mb_height = 1;
    r.s.mb_stride = 2;
    r.s.mb_num = 1;
    r.s.linesize = ls as isize;
    r.s.uvlinesize = uvs as isize;
    // Small adjacent differences (<= 2) so the alpha/beta thresholds let the
    // filter actually modify pixels (a steep gradient is skipped upstream).
    r.s.cur_pic.data[0] = (0..ls * (16 + 2 * edge))
        .map(|i| 128u8.wrapping_add((i % 3) as u8).wrapping_sub(1))
        .collect();
    r.s.cur_pic.data[1] = (0..uvs * (8 + 2 * edge))
        .map(|i| 128u8.wrapping_add((i % 3) as u8).wrapping_sub(1))
        .collect();
    r.s.cur_pic.data[2] = (0..uvs * (8 + 2 * edge))
        .map(|i| 128u8.wrapping_add((i % 3) as u8).wrapping_sub(1))
        .collect();
    r.s.cur_pic.data_offset[0] = edge * ls + edge;
    r.s.cur_pic.data_offset[1] = edge * uvs + edge;
    r.s.cur_pic.data_offset[2] = edge * uvs + edge;
    r.s.cur_pic.mb_type = vec![MB_TYPE_INTRA as u32; 4];
    r.s.cur_pic.qscale_table = vec![10i8; 4];
    r.cbp_luma = vec![0u16; 4];
    r.cbp_chroma = vec![0u8; 4];
    r.deblock_coefs = vec![0u16; 4];
    let lf = r.loop_filter.unwrap();
    lf(&mut r, 0);
    // The small-difference plane must have been modified by the filter.
    let changed = r.s.cur_pic.data[0]
        .iter()
        .enumerate()
        .any(|(i, &b)| b != 128u8.wrapping_add((i % 3) as u8).wrapping_sub(1));
    assert!(changed, "loop filter left the plane untouched");
}

// ============================================================================
// 11. System ffmpeg / ffprobe oracle (optional, PATH walk)
// ============================================================================

// ============================================================================
// 10. System ffmpeg / ffprobe oracle (optional, PATH walk)
//
// The genuine CLI oracle for this module is `av_image_check_size`:
// ffprobe's rawvideo demuxer validates -video_size with exactly the
// AV_PIX_FMT_NONE semantics the C function uses (stride = 8*w + 1024,
// verified against the system 9.1 build: 16384x16384 rejected, 8192x8192
// accepted).  RV40 has no encoder and no CLI surface dumps the internal VLC
// tables or runs the loop filter in isolation, so no other system oracle
// exists.  Binaries whose -version mentions "rustmpeg" are skipped (cargo
// prepends target/debug to PATH).  ORACLE_FFMPEG / ORACLE_FFPROBE override.
// ============================================================================

use std::path::{Path, PathBuf};
use std::process::Command;

fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Locate a system FFmpeg tool.  Cargo prepends the workspace target/debug
/// to PATH, so candidates whose -version mentions "rustmpeg" are skipped.
fn system_bin(name: &str, env_override: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env_override) {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(name);
        if cand.exists() {
            match version_text(&cand) {
                Some(v) if !v.contains("rustmpeg") => return Some(cand),
                _ => {},
            }
        }
    }
    None
}

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustmpeg_rv40_oracle_{tag}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn system_ffmpeg_version() {
    let Some(ff) = system_bin("ffmpeg", "ORACLE_FFMPEG") else {
        eprintln!("ffmpeg not on PATH; skipping system oracle");
        return;
    };
    let v = version_text(&ff).unwrap();
    assert!(
        v.contains("version 9.1"),
        "system ffmpeg is not 9.1: {}",
        v.lines().next().unwrap_or("?")
    );
    let Some(fp) = system_bin("ffprobe", "ORACLE_FFPROBE") else {
        eprintln!("ffprobe not on PATH; skipping");
        return;
    };
    let v = version_text(&fp).unwrap();
    assert!(v.contains("version 9.1"), "system ffprobe is not 9.1");
}

/// Compare `av_image_check_size` verdicts against the system ffprobe's
/// rawvideo demuxer dimension validation (identical NONE semantics).
#[test]
fn system_ffmpeg_av_image_check_size() {
    let Some(probe) = system_bin("ffprobe", "ORACLE_FFPROBE") else {
        eprintln!("ffprobe not on PATH; skipping system oracle");
        return;
    };
    let v = version_text(&probe).unwrap();
    if !v.contains("version 9.1") {
        eprintln!("system ffprobe is not 9.1 ({:?}); skipping", v.lines().next());
        return;
    }
    let dir = scratch_dir("probe");
    let empty = dir.join("empty.bin");
    std::fs::write(&empty, b"").unwrap();

    // (w, h) battery: valid, zero, INT_MAX boundary, stride-overflow.
    let cases: &[(u32, u32)] = &[
        (1, 1),
        (2, 2),
        (16, 16),
        (160, 120),
        (1920, 1080),
        (8192, 8192),
        (16384, 16384), // stride*(h+128) >= INT_MAX -> invalid
        (32768, 32768),
        (65535, 65535),
        (46341, 1),
        (1, 46341),
        (100000, 1),
        (1, 100000),
        (0x8000_0000, 1),
        (1, 0x8000_0000),
    ];
    for &(w, h) in cases {
        let size = format!("{w}x{h}");
        let out = Command::new(&probe)
            .args([
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "yuv420p",
                "-video_size",
                &size,
                "-i",
                empty.to_str().unwrap(),
            ])
            .output();
        let Ok(out) = out else {
            eprintln!("ffprobe spawn failed for {size}; skipping");
            return;
        };
        // exit 0 = accepted, 1 = rejected (0x0 is rejected by the video_size
        // parser itself, which is not av_image_check_size — excluded above).
        let ffprobe_ok = out.status.success();
        let ours_ok = av_image_check_size(w, h) == 0;
        assert_eq!(
            ours_ok, ffprobe_ok,
            "av_image_check_size({w},{h}) vs ffprobe: ours={ours_ok} ffprobe={ffprobe_ok}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

