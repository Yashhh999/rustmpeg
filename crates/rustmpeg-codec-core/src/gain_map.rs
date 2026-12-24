//! `libavcodec/gain_map.c` + `gain_map.h` - literal port of FFmpeg
//! release/9.1: serialization of `AVGainMapParams` into an Ultra HDR XMP
//! packet.
//!
//! # Coverage
//!
//! * `FF_GAIN_MAP_VERSION`, `FF_GAIN_MAP_XMP_IDENT`,
//!   `FF_GAIN_MAP_XMP_NAMESPACE` and `FF_GAIN_MAP_XMP_MAX_LEN`
//!   (`gain_map.h`).
//! * [`ff_gain_map_params_check_xmp`] and [`ff_gain_map_params_to_xmp`].
//!
//! # Mapping onto the local model
//!
//! * `AVGainMapParams` / `AVGainMapChannel` and the validation helpers come
//!   from `rustmpeg_util::gain_map` (the port of `libavutil/gain_map.c`), and
//!   `av_cmp_q` from `rustmpeg_util::rational`, exactly like the C file's
//!   includes.
//! * C's `snprintf(buf, 1024, XMP_GAIN_MAP_TEMPLATE, ...)` uses `%g` with the
//!   default precision of 6 significant digits. Rust has no `%g` formatter, so
//!   [`format_g`] implements the C rules: 6 significant digits, scientific
//!   notation when the decimal exponent is `< -4` or `>= 6`, trailing zeros
//!   stripped, and exponents printed as `e+05` / `e-05`.
//! * The C `!p || !buf` check is modelled with `Option` arguments; the C
//!   `AVERROR(ENOTSUP)` is the POSIX value `-95` (same constant as
//!   `bsf::AVERROR_ENOTSUP`; the mingw/Windows `errno.h` value of `ENOTSUP`
//!   is 129, so a Windows C build would return `-129` internally).
//!
//! # Documented limits
//!
//! * C requires `buf` to have `FF_GAIN_MAP_XMP_MAX_LEN` (1024) writable bytes
//!   and does not know the real allocation size. The port also rejects a
//!   slice shorter than `formatted_len + 1` with `AVERROR_BUG` instead of
//!   writing past the slice.
//! * `av_q2d()` is `AVRational::q2d()` (the local `AVRational` helper).
//!
//! # Traps
//!
//! * `ff_gain_map_params_check_xmp()` first validates the struct with
//!   `av_gain_map_params_validate()`: an invalid struct yields `0` (not an
//!   error), and `ff_gain_map_params_to_xmp()` then returns
//!   `AVERROR(ENOTSUP)`, not `AVERROR_INVALIDDATA`.
//! * Non-identical channels are accepted only when `nb_channels == 1`; with
//!   `nb_channels == 3` all three channel parameter sets must compare equal.
//! * When `base_hdr_headroom` is greater than `alternate_hdr_headroom`
//!   (`base_is_hdr`), `OffsetSDR`/`OffsetHDR` and
//!   `HDRCapacityMin`/`HDRCapacityMax` are swapped and `BaseRenditionIsHDR`
//!   is `"True"` instead of `"False"`.

use rustmpeg_util::error::{AVERROR_BUG, averror};
use rustmpeg_util::gain_map::{
    AVGainMapParams, av_gain_map_channels_identical, av_gain_map_params_validate,
};
use rustmpeg_util::{AVRational, av_cmp_q};

/// `FF_GAIN_MAP_VERSION` (`gain_map.h`): may differ from
/// `AV_ISO21496_VERSION` if libraries are out of sync.
pub const FF_GAIN_MAP_VERSION: i32 = 0;

/// `FF_GAIN_MAP_XMP_IDENT` (`gain_map.h`).
pub const FF_GAIN_MAP_XMP_IDENT: &str = "http://ns.adobe.com/xap/1.0/";

/// `FF_GAIN_MAP_XMP_NAMESPACE` (`gain_map.h`).
pub const FF_GAIN_MAP_XMP_NAMESPACE: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";

/// `FF_GAIN_MAP_XMP_MAX_LEN` (`gain_map.h`).
pub const FF_GAIN_MAP_XMP_MAX_LEN: usize = 1024;

/// POSIX `AVERROR(ENOTSUP)` (`ENOTSUP` is 95 on Linux; the crate's
/// `bsf::AVERROR_ENOTSUP` uses the same value).
pub const AVERROR_ENOTSUP: i32 = -95;

/// C `%g` with the default precision of 6 significant digits.
fn format_g(value: f64) -> String {
    const PRECISION: usize = 6;
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_string()
        } else {
            "inf".to_string()
        };
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }

    let neg = value.is_sign_negative();
    let abs = value.abs();
    // Rust's {:.5e} gives a mantissa with PRECISION significant digits and
    // the decimal exponent; split it apart to apply the %g style choice.
    let sci = format!("{abs:.prec$e}", prec = PRECISION - 1);
    let (mantissa, exp_str) = sci.split_once('e').expect("scientific format has e");
    let exp: i32 = exp_str.parse().expect("valid exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    debug_assert_eq!(digits.len(), PRECISION);

    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if exp < -4 || exp >= PRECISION as i32 {
        let frac = digits[1..].trim_end_matches('0');
        out.push_str(&digits[..1]);
        if !frac.is_empty() {
            out.push('.');
            out.push_str(frac);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp.unsigned_abs()));
    } else {
        let mut fixed = if exp >= 0 {
            let int_len = exp as usize + 1;
            let int_part = &digits[..int_len];
            let frac_part = &digits[int_len..];
            if frac_part.is_empty() {
                int_part.to_string()
            } else {
                format!("{int_part}.{frac_part}")
            }
        } else {
            let zeros = (-exp - 1) as usize;
            format!("0.{}{}", "0".repeat(zeros), digits)
        };
        if let Some(dot) = fixed.find('.') {
            let mut end = fixed.len();
            let bytes = fixed.as_bytes();
            while end > dot + 1 && bytes[end - 1] == b'0' {
                end -= 1;
            }
            if end == dot + 1 {
                end = dot;
            }
            fixed.truncate(end);
        }
        out.push_str(&fixed);
    }
    out
}

/// `ff_gain_map_params_check_xmp()`: returns `1` when the parameters can be
/// encoded as XMP gain metadata, `0` otherwise.
#[must_use]
pub fn ff_gain_map_params_check_xmp(p: &AVGainMapParams) -> i32 {
    if av_gain_map_params_validate(p) < 0 {
        return 0;
    }

    if p.version > FF_GAIN_MAP_VERSION {
        return 0; /* e.g. libraries out of sync */
    }

    /* XMP gain maps only store one set of parameters (shared across channels),
     * have no way to describe a map applied in the alternate rendition's
     * color space, and explicitly reject no-op parameters */
    i32::from(
        (p.nb_channels == 1 || av_gain_map_channels_identical(p) != 0)
            && p.use_base_color_space != 0
            && av_cmp_q(p.alternate_hdr_headroom, p.base_hdr_headroom) != 0,
    )
}

/// `ff_gain_map_params_to_xmp()`: serialize `p` as an Ultra HDR XMP packet
/// into `buf`.
///
/// Returns the number of bytes written (excluding the NUL terminator),
/// `AVERROR(EINVAL)` for a null argument, `AVERROR(ENOTSUP)` when
/// [`ff_gain_map_params_check_xmp`] fails, or `AVERROR_BUG` when the
/// serialized packet does not fit in [`FF_GAIN_MAP_XMP_MAX_LEN`].
pub fn ff_gain_map_params_to_xmp(p: Option<&AVGainMapParams>, buf: Option<&mut [u8]>) -> i32 {
    let (Some(p), Some(buf)) = (p, buf) else {
        return averror(22); // AVERROR(EINVAL)
    };

    if ff_gain_map_params_check_xmp(p) == 0 {
        return AVERROR_ENOTSUP;
    }

    let ch = &p.channels[0];
    let mut offset_sdr: AVRational = ch.base_offset;
    let mut offset_hdr: AVRational = ch.alternate_offset;
    let mut hdr_cap_min: AVRational = p.base_hdr_headroom;
    let mut hdr_cap_max: AVRational = p.alternate_hdr_headroom;

    let base_is_hdr = av_cmp_q(p.base_hdr_headroom, p.alternate_hdr_headroom) > 0;
    if base_is_hdr {
        std::mem::swap(&mut offset_sdr, &mut offset_hdr);
        std::mem::swap(&mut hdr_cap_min, &mut hdr_cap_max);
    }

    let text = format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"XMP Core 5.5.0\">\n\
         \x20\x20<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
         \x20\x20\x20\x20<rdf:Description rdf:about=\"\"\n\
         \x20\x20\x20\x20\x20xmlns:hdrgm=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:Version=\"1.0\"\n\
         \x20\x20\x20\x20\x20hdrgm:GainMapMin=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:GainMapMax=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:Gamma=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:OffsetSDR=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:OffsetHDR=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:HDRCapacityMin=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:HDRCapacityMax=\"{}\"\n\
         \x20\x20\x20\x20\x20hdrgm:BaseRenditionIsHDR=\"{}\"/>\n\
         \x20\x20</rdf:RDF>\n\
         </x:xmpmeta>",
        FF_GAIN_MAP_XMP_NAMESPACE,
        format_g(ch.gain_map_min.q2d()),
        format_g(ch.gain_map_max.q2d()),
        format_g(ch.gamma.q2d()),
        format_g(offset_sdr.q2d()),
        format_g(offset_hdr.q2d()),
        format_g(hdr_cap_min.q2d()),
        format_g(hdr_cap_max.q2d()),
        if base_is_hdr { "True" } else { "False" },
    );

    let size = FF_GAIN_MAP_XMP_MAX_LEN;
    let ret = text.len();
    if ret >= size {
        return AVERROR_BUG;
    }
    if buf.len() <= ret {
        return AVERROR_BUG;
    }
    buf[..ret].copy_from_slice(text.as_bytes());
    buf[ret] = 0;

    ret as i32
}
