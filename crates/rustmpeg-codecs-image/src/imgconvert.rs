//! `imgconvert.c` - miscellaneous image conversion routines.
//!
//! Upstream file (release/9.1) contains exactly one function,
//! `avcodec_find_best_pix_fmt_of_list()`, which folds `av_find_best_pix_fmt_of_2()`
//! over a NULL-terminated candidate list while threading the loss value through.
//!
//! `rustmpeg-util` already ports `get_pix_fmt_score`, `av_get_pix_fmt_loss` and
//! `av_get_padded_bits_per_pixel` (libavutil/pixdesc.c), but its
//! `av_find_best_pix_fmt_of_2` intentionally drops the `loss_ptr` out-parameter.
//! The list function depends on that out-parameter (it is fed back as the loss
//! mask of the next iteration), so the loss-aware variant is reproduced here,
//! literally following the C code.

use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixscore::{
    av_get_padded_bits_per_pixel, av_get_pix_fmt_loss, get_pix_fmt_score, FF_LOSS_ALPHA,
};

/// `AV_PIX_FMT_NONE` (libavutil/pixfmt.h): the list terminator.
pub const AV_PIX_FMT_NONE: i32 = -1;

/// `av_find_best_pix_fmt_of_2()` (libavutil/pixdesc.c) including the
/// `loss_ptr` in/out parameter. `loss_ptr` is `None` for a NULL pointer.
pub fn av_find_best_pix_fmt_of_2(
    dst_pix_fmt1: i32,
    dst_pix_fmt2: i32,
    src_pix_fmt: i32,
    has_alpha: bool,
    loss_ptr: Option<&mut i32>,
) -> i32 {
    let desc1 = av_pix_fmt_desc_get(dst_pix_fmt1);
    let desc2 = av_pix_fmt_desc_get(dst_pix_fmt2);

    let dst_pix_fmt = match (desc1, desc2) {
        (None, _) => dst_pix_fmt2,
        (_, None) => dst_pix_fmt1,
        (Some(desc1), Some(desc2)) => {
            let mut loss_mask: u32 = match &loss_ptr {
                Some(loss) => !(**loss as u32),
                None => !0u32,
            };
            if !has_alpha {
                loss_mask &= !FF_LOSS_ALPHA;
            }

            let (score1, _loss1) = get_pix_fmt_score(dst_pix_fmt1, src_pix_fmt, loss_mask);
            let (score2, _loss2) = get_pix_fmt_score(dst_pix_fmt2, src_pix_fmt, loss_mask);

            if score1 == score2 {
                let b1 = av_get_padded_bits_per_pixel(dst_pix_fmt1);
                let b2 = av_get_padded_bits_per_pixel(dst_pix_fmt2);
                if b2 != b1 {
                    if b2 < b1 {
                        dst_pix_fmt2
                    } else {
                        dst_pix_fmt1
                    }
                } else if desc2.nb_components < desc1.nb_components {
                    dst_pix_fmt2
                } else {
                    dst_pix_fmt1
                }
            } else if score1 < score2 {
                dst_pix_fmt2
            } else {
                dst_pix_fmt1
            }
        }
    };

    if let Some(loss) = loss_ptr {
        *loss = av_get_pix_fmt_loss(dst_pix_fmt, src_pix_fmt, has_alpha);
    }
    dst_pix_fmt
}

/// `avcodec_find_best_pix_fmt_of_list()` (libavcodec/imgconvert.c).
///
/// `pix_fmt_list` is terminated by [`AV_PIX_FMT_NONE`] or by the end of the
/// slice. `loss_ptr` is the C `int *loss_ptr`: on entry it seeds the loss mask
/// (when `Some`), on exit it receives the loss of the chosen format. For an
/// empty list the C function copies an uninitialized `loss`, so the port
/// leaves the out-parameter untouched instead.
pub fn avcodec_find_best_pix_fmt_of_list(
    pix_fmt_list: &[i32],
    src_pix_fmt: i32,
    has_alpha: bool,
    loss_ptr: Option<&mut i32>,
) -> i32 {
    let mut best = AV_PIX_FMT_NONE;
    let mut loss = 0i32;

    for &fmt in pix_fmt_list {
        if fmt == AV_PIX_FMT_NONE {
            break;
        }
        loss = match &loss_ptr {
            Some(v) => **v,
            None => 0,
        };
        best = av_find_best_pix_fmt_of_2(best, fmt, src_pix_fmt, has_alpha, Some(&mut loss));
    }

    if let Some(v) = loss_ptr {
        if best != AV_PIX_FMT_NONE {
            *v = loss;
        }
    }
    best
}
