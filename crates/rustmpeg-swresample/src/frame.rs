//! `AVFrame`-based conversion - literal port of
//! `libswresample/swresample_frame.c` (release/9.1): `swr_config_frame`,
//! `config_changed`, `convert_frame`, `available_samples` and
//! `swr_convert_frame`.
//!
//! The Rust frame lives in [`rustmpeg_util::AVFrame`] (planes in `buf`/
//! `extended_buf` with `data_offset`, `linesize`, `nb_samples`, `format`,
//! `sample_rate`, `ch_layout`). `swr_config_frame` copies the frame's
//! channel layout / format / sample rate into the `ichl`/`isf`/`isr` and
//! `ochl`/`osf`/`osr` options after `swr_close`; `swr_convert_frame` auto-
//! initializes the context, rejects changed input/output parameters with
//! `AVERROR_INPUT_CHANGED` / `AVERROR_OUTPUT_CHANGED`, auto-allocates the
//! output frame when `linesize[0] == 0` (sizing it from `swr_get_delay` +
//! `in->nb_samples * out_rate / in_rate`), derives the capacity from
//! `linesize[0]` when `nb_samples` is 0, and calls `swr_convert`.
//!
//! Documented limits:
//! - `AVFrame`'s `extended_data` pointer array is modeled by the frame's
//!   per-plane buffers (`plane`/`plane_mut`, including `extended_buf` for
//!   more than 8 planes).
//! - `swr_convert_frame` returns `Result<(), i32>` (0 in C maps to `Ok(())`)
//!   and propagates the exact negative error codes from `swr_init` /
//!   `swr_convert` / `av_frame_get_buffer`.
//! - `available_samples` mirrors C's integer division; a zero bytes-per-sample
//!   or zero channel count (C UB) returns 0 instead of dividing by zero.

use rustmpeg_util::error::{AVERROR_INPUT_CHANGED, AVERROR_OUTPUT_CHANGED};
use rustmpeg_util::frame::AVFrame;
use rustmpeg_util::{
    av_frame_get_buffer, av_get_bytes_per_sample, av_sample_fmt_is_planar,
    AV_NUM_DATA_POINTERS,
};

use crate::channel_layout::av_channel_layout_compare;
use crate::context::SwrContext;
use crate::options::from_util_chlayout;

/// `swr_config_frame(SwrContext *s, const AVFrame *out, const AVFrame *in)`.
///
/// Copies the output and/or input frame parameters into the context options.
/// Starts by closing the context (`swr_close`: clears the conversion state),
/// exactly like C.
///
/// # Errors
///
/// Always `Ok(())` in this port (the C `av_opt_set_*` calls on these option
/// types cannot fail for valid field values; `av_channel_layout_copy` has no
/// failure mode in Rust).
pub fn swr_config_frame(
    s: &mut SwrContext,
    out: Option<&AVFrame>,
    in_: Option<&AVFrame>,
) -> Result<(), i32> {
    s.swr_close();

    if let Some(input) = in_ {
        s.user_in_chlayout = from_util_chlayout(&input.ch_layout);
        s.in_sample_fmt = input.format;
        s.in_sample_rate = input.sample_rate;
    }

    if let Some(output) = out {
        s.user_out_chlayout = from_util_chlayout(&output.ch_layout);
        s.out_sample_fmt = output.format;
        s.out_sample_rate = output.sample_rate;
    }

    Ok(())
}

/// `config_changed(SwrContext *s, const AVFrame *out, const AVFrame *in)`.
///
/// Returns 0 when both frames (where given) match the context's configured
/// input/output parameters, otherwise the bitwise OR of
/// `AVERROR_INPUT_CHANGED` / `AVERROR_OUTPUT_CHANGED`.
#[must_use]
pub fn config_changed(
    s: &SwrContext,
    out: Option<&AVFrame>,
    in_: Option<&AVFrame>,
) -> i32 {
    let mut ret = 0;

    if let Some(input) = in_ {
        let layout = from_util_chlayout(&input.ch_layout);
        if av_channel_layout_compare(&s.in_ch_layout, &layout) != 0
            || s.in_sample_rate != input.sample_rate
            || s.in_sample_fmt != input.format
        {
            ret |= AVERROR_INPUT_CHANGED;
        }
    }

    if let Some(output) = out {
        let layout = from_util_chlayout(&output.ch_layout);
        if av_channel_layout_compare(&s.out_ch_layout, &layout) != 0
            || s.out_sample_rate != output.sample_rate
            || s.out_sample_fmt != output.format
        {
            ret |= AVERROR_OUTPUT_CHANGED;
        }
    }

    ret
}

fn plane_count(format: i32, channels: i32) -> usize {
    if av_sample_fmt_is_planar(format) {
        channels.max(1) as usize
    } else {
        1
    }
}

fn output_planes_mut(frame: &mut AVFrame, count: usize) -> Result<Vec<&mut [u8]>, i32> {
    let offsets = frame.data_offset;
    let ext_offsets = frame.extended_data_offset.clone();
    let mut planes = Vec::with_capacity(count);

    {
        let n = count.min(AV_NUM_DATA_POINTERS);
        for (i, slot) in frame.buf.iter_mut().take(n).enumerate() {
            let Some(buf) = slot.as_mut() else {
                return Err(-22);
            };
            let data = buf.make_mut();
            let off = offsets[i].min(data.len());
            planes.push(&mut data[off..]);
        }
    }
    {
        let n = count.saturating_sub(AV_NUM_DATA_POINTERS);
        for (j, buf) in frame.extended_buf.iter_mut().take(n).enumerate() {
            let data = buf.make_mut();
            let off = ext_offsets.get(j).copied().unwrap_or(0).min(data.len());
            planes.push(&mut data[off..]);
        }
    }

    if planes.len() != count {
        return Err(-22);
    }
    Ok(planes)
}

fn input_planes(frame: &AVFrame) -> Result<Vec<&[u8]>, i32> {
    let count = plane_count(frame.format, frame.ch_layout.nb_channels);
    let mut planes = Vec::with_capacity(count);
    for i in 0..count {
        if !frame.plane_exists(i) {
            if frame.nb_samples > 0 {
                return Err(-22);
            }
            planes.push(&[] as &[u8]);
            continue;
        }
        let p = frame.plane(i);
        if frame.nb_samples > 0 && p.is_empty() {
            return Err(-22);
        }
        planes.push(p);
    }
    Ok(planes)
}

/// `convert_frame(SwrContext *s, AVFrame *out, const AVFrame *in)`.
fn convert_frame(
    s: &mut SwrContext,
    mut out: Option<&mut AVFrame>,
    in_: Option<&AVFrame>,
) -> Result<(), i32> {
    let out_nb_samples = out.as_ref().map_or(0, |f| f.nb_samples);
    let in_nb_samples = in_.map_or(0, |f| f.nb_samples);

    let in_planes = match in_ {
        Some(frame) => input_planes(frame)?,
        None => Vec::new(),
    };

    let result = {
        let mut out_planes = match out.as_mut() {
            Some(frame) => {
                let count = plane_count(frame.format, frame.ch_layout.nb_channels);
                output_planes_mut(frame, count)?
            }
            None => Vec::new(),
        };
        s.convert(&mut out_planes, out_nb_samples, &in_planes, in_nb_samples)
    };

    match result {
        Ok(ret) => {
            if let Some(frame) = out {
                frame.nb_samples = ret;
            }
            Ok(())
        }
        Err(err) => {
            if let Some(frame) = out {
                frame.nb_samples = 0;
            }
            Err(err)
        }
    }
}

/// `available_samples(AVFrame *out)`.
#[must_use]
pub fn available_samples(out: &AVFrame) -> i32 {
    let bytes_per_sample = av_get_bytes_per_sample(out.format);
    if bytes_per_sample <= 0 {
        return 0;
    }
    let samples = out.linesize[0] / bytes_per_sample;
    if av_sample_fmt_is_planar(out.format) {
        samples
    } else {
        let channels = out.ch_layout.nb_channels;
        if channels <= 0 {
            0
        } else {
            samples / channels
        }
    }
}

/// `swr_convert_frame(SwrContext *s, AVFrame *out, const AVFrame *in)`.
///
/// Auto-initializes on the first call via `swr_config_frame` + `swr_init`,
/// rejects changed input/output parameters, allocates the output frame when
/// it has no buffer (`linesize[0] == 0`), and converts. Sets
/// `out.nb_samples` to the number of samples produced (0 on error).
///
/// # Errors
///
/// Returns the exact error code from `swr_init`, `av_frame_get_buffer`,
/// `config_changed` (`AVERROR_INPUT_CHANGED`, `AVERROR_OUTPUT_CHANGED` or
/// their OR) or `swr_convert`.
pub fn swr_convert_frame(
    s: &mut SwrContext,
    mut out: Option<&mut AVFrame>,
    in_: Option<&AVFrame>,
) -> Result<(), i32> {
    let mut setup = false;

    if !s.is_initialized() {
        swr_config_frame(s, out.as_deref(), in_)?;
        s.init()?;
        setup = true;
    } else {
        let ret = config_changed(s, out.as_deref(), in_);
        if ret != 0 {
            return Err(ret);
        }
    }

    if let Some(frame) = out.as_mut() {
        if frame.linesize[0] == 0 {
            let mut nb_samples = s.get_delay(i64::from(s.out_sample_rate)) + 3;
            if let Some(input) = in_ {
                nb_samples += i64::from(input.nb_samples) * i64::from(s.out_sample_rate)
                    / i64::from(s.in_sample_rate);
            }
            frame.nb_samples = nb_samples as i32;
            let ret = av_frame_get_buffer(frame, 0);
            if ret < 0 {
                if setup {
                    s.swr_close();
                }
                return Err(ret);
            }
        } else if frame.nb_samples == 0 {
            frame.nb_samples = available_samples(frame);
        }
    }

    convert_frame(s, out, in_)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::{
        AVBuffer, AVChannelLayout as UtilLayout, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16,
    };

    fn util_layout(order: i32, nb_channels: i32, mask: u64) -> UtilLayout {
        UtilLayout {
            order,
            nb_channels,
            mask,
            map: Vec::new(),
        }
    }

    fn packed_frame(data: &[u8], format: i32, rate: i32, layout: UtilLayout, samples: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = format;
        f.sample_rate = rate;
        f.ch_layout = layout;
        f.nb_samples = samples;
        f.linesize[0] = data.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(data));
        f
    }

    #[test]
    fn config_frame_sets_options_and_close_resets_state() {
        let mut s = SwrContext::new();
        let in_frame = packed_frame(&[0u8; 8], AV_SAMPLE_FMT_S16, 44100, util_layout(1, 2, 0x3), 2);
        let out_frame = packed_frame(&[0u8; 16], AV_SAMPLE_FMT_FLT, 48000, util_layout(1, 1, 0x4), 2);
        swr_config_frame(&mut s, Some(&out_frame), Some(&in_frame)).unwrap();
        assert_eq!(s.in_sample_fmt, AV_SAMPLE_FMT_S16);
        assert_eq!(s.in_sample_rate, 44100);
        assert_eq!(s.user_in_chlayout.nb_channels, 2);
        assert_eq!(s.out_sample_fmt, AV_SAMPLE_FMT_FLT);
        assert_eq!(s.out_sample_rate, 48000);
        assert_eq!(s.user_out_chlayout.nb_channels, 1);
        assert!(!s.is_initialized());
    }

    #[test]
    fn config_changed_reports_input_and_output() {
        let mut s = SwrContext::alloc_set_opts(
            0x4,
            AV_SAMPLE_FMT_FLT,
            48000,
            0x3,
            AV_SAMPLE_FMT_S16,
            44100,
        )
        .unwrap();
        let in_ok = packed_frame(&[0u8; 8], AV_SAMPLE_FMT_S16, 44100, util_layout(1, 2, 0x3), 2);
        let out_ok = packed_frame(&[0u8; 16], AV_SAMPLE_FMT_FLT, 48000, util_layout(1, 1, 0x4), 2);
        assert_eq!(config_changed(&s, Some(&out_ok), Some(&in_ok)), 0);
        let in_bad = packed_frame(&[0u8; 8], AV_SAMPLE_FMT_S16, 48000, util_layout(1, 2, 0x3), 2);
        assert_eq!(config_changed(&s, None, Some(&in_bad)), AVERROR_INPUT_CHANGED);
        let out_bad = packed_frame(&[0u8; 16], AV_SAMPLE_FMT_FLT, 44100, util_layout(1, 1, 0x4), 2);
        assert_eq!(config_changed(&s, Some(&out_bad), None), AVERROR_OUTPUT_CHANGED);
        assert_eq!(
            config_changed(&s, Some(&out_bad), Some(&in_bad)),
            AVERROR_INPUT_CHANGED | AVERROR_OUTPUT_CHANGED
        );
        let _ = &mut s;
    }

    #[test]
    fn available_samples_planar_and_packed() {
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_FLT;
        f.linesize[0] = 16;
        f.ch_layout = util_layout(1, 2, 0x3);
        assert_eq!(available_samples(&f), 2);
        f.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        assert_eq!(available_samples(&f), 4);
    }

    #[test]
    fn swr_convert_frame_auto_alloc_and_convert() {
        // 4 s16 mono samples -> flt mono at the same rate.
        let input: Vec<u8> = [0i16, 16384, -32768, 32767]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut in_frame = packed_frame(&input, AV_SAMPLE_FMT_S16, 48000, util_layout(1, 1, 0x4), 4);
        let mut out = AVFrame::new();
        out.format = AV_SAMPLE_FMT_FLT;
        out.sample_rate = 48000;
        out.ch_layout = util_layout(1, 1, 0x4);
        let mut s = SwrContext::new();
        swr_convert_frame(&mut s, Some(&mut out), Some(&in_frame)).unwrap();
        assert_eq!(out.nb_samples, 4);
        let data = out.plane(0);
        assert_eq!(f32::from_le_bytes(data[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(data[4..8].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(data[8..12].try_into().unwrap()), -1.0);
        // Changed input parameters are rejected on the second call.
        in_frame.sample_rate = 44100;
        out.linesize = [0; AV_NUM_DATA_POINTERS];
        out.nb_samples = 0;
        assert_eq!(
            swr_convert_frame(&mut s, Some(&mut out), Some(&in_frame)),
            Err(AVERROR_INPUT_CHANGED)
        );
    }
}
