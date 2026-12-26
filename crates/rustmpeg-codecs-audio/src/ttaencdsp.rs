/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! TTA encoder DSP - literal port of `libavcodec/ttaencdsp.c`.

#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss, clippy::cast_possible_truncation)]

/// `TTAEncDSPContext` (ttaencdsp.h) - only the C scalar path is ported.
#[derive(Debug, Clone, Copy, Default)]
pub struct TtaEncDspContext;

impl TtaEncDspContext {
    /// `ff_ttaencdsp_init()`.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// `filter_process` / `ttaenc_filter_process_c`.
    ///
    /// `qmi` and `dx`/`dl` are 8-element slices, matching the C arrays.
    #[allow(clippy::too_many_arguments)]
    pub fn filter_process(
        &self,
        qmi: &mut [i32; 8],
        dx: &mut [i32; 8],
        dl: &mut [i32; 8],
        error: &mut i32,
        in_sample: i32,
        shift: i32,
        round_in: i32,
    ) -> i32 {
        ttaenc_filter_process_c(qmi, dx, dl, error, in_sample, shift, round_in)
    }
}

/// `ttaenc_filter_process_c`.
#[allow(clippy::too_many_arguments)]
pub fn ttaenc_filter_process_c(
    qmi: &mut [i32; 8],
    dx: &mut [i32; 8],
    dl: &mut [i32; 8],
    error: &mut i32,
    in_sample: i32,
    shift: i32,
    round_in: i32,
) -> i32 {
    // uint32_t *qm = qmi;
    let mut qm = [0u32; 8];
    for i in 0..8 {
        qm[i] = qmi[i] as u32;
    }

    if *error < 0 {
        qm[0] = qm[0].wrapping_sub(dx[0] as u32);
        qm[1] = qm[1].wrapping_sub(dx[1] as u32);
        qm[2] = qm[2].wrapping_sub(dx[2] as u32);
        qm[3] = qm[3].wrapping_sub(dx[3] as u32);
        qm[4] = qm[4].wrapping_sub(dx[4] as u32);
        qm[5] = qm[5].wrapping_sub(dx[5] as u32);
        qm[6] = qm[6].wrapping_sub(dx[6] as u32);
        qm[7] = qm[7].wrapping_sub(dx[7] as u32);
    } else if *error > 0 {
        qm[0] = qm[0].wrapping_add(dx[0] as u32);
        qm[1] = qm[1].wrapping_add(dx[1] as u32);
        qm[2] = qm[2].wrapping_add(dx[2] as u32);
        qm[3] = qm[3].wrapping_add(dx[3] as u32);
        qm[4] = qm[4].wrapping_add(dx[4] as u32);
        qm[5] = qm[5].wrapping_add(dx[5] as u32);
        qm[6] = qm[6].wrapping_add(dx[6] as u32);
        qm[7] = qm[7].wrapping_add(dx[7] as u32);
    }

    let mut round = round_in as i64;
    round += i64::from(dl[0]) * i64::from(qm[0] as i32)
        + i64::from(dl[1]) * i64::from(qm[1] as i32)
        + i64::from(dl[2]) * i64::from(qm[2] as i32)
        + i64::from(dl[3]) * i64::from(qm[3] as i32)
        + i64::from(dl[4]) * i64::from(qm[4] as i32)
        + i64::from(dl[5]) * i64::from(qm[5] as i32)
        + i64::from(dl[6]) * i64::from(qm[6] as i32)
        + i64::from(dl[7]) * i64::from(qm[7] as i32);
    let round = round as i32;

    dx[0] = dx[1];
    dx[1] = dx[2];
    dx[2] = dx[3];
    dx[3] = dx[4];
    dl[0] = dl[1];
    dl[1] = dl[2];
    dl[2] = dl[3];
    dl[3] = dl[4];

    dx[4] = ((dl[4] >> 30) | 1);
    dx[5] = ((dl[5] >> 30) | 2) & !1;
    dx[6] = ((dl[6] >> 30) | 2) & !1;
    dx[7] = ((dl[7] >> 30) | 4) & !3;

    let dl5_old = dl[5];
    let dl6_old = dl[6];
    let dl7_old = dl[7];
    dl[4] = (0u32.wrapping_sub(dl5_old as u32)) as i32;
    dl[5] = (0u32.wrapping_sub(dl6_old as u32)) as i32;
    dl[6] = (in_sample as u32).wrapping_sub(dl7_old as u32) as i32;
    dl[7] = in_sample;
    dl[5] = (dl[5] as u32).wrapping_add(dl[6] as u32) as i32;
    dl[4] = (dl[4] as u32).wrapping_add(dl[5] as u32) as i32;

    let mut out = in_sample;
    out = out.wrapping_sub(round >> shift);
    *error = out;

    for i in 0..8 {
        qmi[i] = qm[i] as i32;
    }

    out
}

/// `ff_ttaencdsp_init` equivalent - returns default scalar context.
#[must_use]
pub fn ff_ttaencdsp_init() -> TtaEncDspContext {
    TtaEncDspContext::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ttaenc_filter_process_zero_state() {
        let mut qmi = [0i32; 8];
        let mut dx = [0i32; 8];
        let mut dl = [0i32; 8];
        let mut err = 0i32;
        let out = ttaenc_filter_process_c(&mut qmi, &mut dx, &mut dl, &mut err, 12345, 0, 0);
        assert_eq!(out, 12345);
        assert_eq!(err, 12345);
        assert_eq!(dl[7], 12345);
        assert_eq!(dl[6], 12345);
        // dl[5] = -dl6_old + dl[6] = 0 + 12345
        assert_eq!(dl[5], 12345);
        // dl[4] = -dl5_old + dl[5] = 0 + 12345
        assert_eq!(dl[4], 12345);
    }

    #[test]
    fn ttaenc_filter_process_matches_c_wrapping() {
        // Deterministic case exercising negative error and wrapping.
        let mut qmi = [1, -2, 3, -4, 5, -6, 7, -8];
        let mut dx = [10, -20, 30, -40, 50, -60, 70, -80];
        let mut dl = [100, -200, 300, -400, 500, -600, 700, -800];
        let mut err = -1;
        let out = ttaenc_filter_process_c(&mut qmi, &mut dx, &mut dl, &mut err, 999, 3, 7);
        // Manually compute expected with same operations.
        let mut qm = [1u32, (-2i32) as u32, 3u32, (-4i32) as u32, 5u32, (-6i32) as u32, 7u32, (-8i32) as u32];
        // error < 0 => subtract dx
        qm[0] = qm[0].wrapping_sub(10u32);
        qm[1] = qm[1].wrapping_sub((-20i32) as u32);
        qm[2] = qm[2].wrapping_sub(30u32);
        qm[3] = qm[3].wrapping_sub((-40i32) as u32);
        qm[4] = qm[4].wrapping_sub(50u32);
        qm[5] = qm[5].wrapping_sub((-60i32) as u32);
        qm[6] = qm[6].wrapping_sub(70u32);
        qm[7] = qm[7].wrapping_sub((-80i32) as u32);
        let mut round: i64 = 7;
        let dl0 = [100i32, -200, 300, -400, 500, -600, 700, -800];
        round += i64::from(dl0[0]) * i64::from(qm[0] as i32)
            + i64::from(dl0[1]) * i64::from(qm[1] as i32)
            + i64::from(dl0[2]) * i64::from(qm[2] as i32)
            + i64::from(dl0[3]) * i64::from(qm[3] as i32)
            + i64::from(dl0[4]) * i64::from(qm[4] as i32)
            + i64::from(dl0[5]) * i64::from(qm[5] as i32)
            + i64::from(dl0[6]) * i64::from(qm[6] as i32)
            + i64::from(dl0[7]) * i64::from(qm[7] as i32);
        let round = round as i32;
        let mut dx_exp = [10i32, -20, 30, -40, 50, -60, 70, -80];
        let mut dl_exp = dl0;
        dx_exp[0]=dx_exp[1]; dx_exp[1]=dx_exp[2]; dx_exp[2]=dx_exp[3]; dx_exp[3]=dx_exp[4];
        dl_exp[0]=dl_exp[1]; dl_exp[1]=dl_exp[2]; dl_exp[2]=dl_exp[3]; dl_exp[3]=dl_exp[4];
        dx_exp[4]=((dl0[4]>>30)|1);
        dx_exp[5]=((dl0[5]>>30)|2) & !1;
        dx_exp[6]=((dl0[6]>>30)|2) & !1;
        dx_exp[7]=((dl0[7]>>30)|4) & !3;
        let dl5_old=dl0[5]; let dl6_old=dl0[6]; let dl7_old=dl0[7];
        dl_exp[4]=(0u32.wrapping_sub(dl5_old as u32)) as i32;
        dl_exp[5]=(0u32.wrapping_sub(dl6_old as u32)) as i32;
        dl_exp[6]=(999u32).wrapping_sub(dl7_old as u32) as i32;
        dl_exp[7]=999;
        dl_exp[5]=(dl_exp[5] as u32).wrapping_add(dl_exp[6] as u32) as i32;
        dl_exp[4]=(dl_exp[4] as u32).wrapping_add(dl_exp[5] as u32) as i32;
        let expected = 999i32.wrapping_sub(round >> 3);
        assert_eq!(out, expected);
        assert_eq!(err, expected);
        assert_eq!(dx, dx_exp);
        assert_eq!(dl, dl_exp);
        assert_eq!(qmi, [qm[0] as i32, qm[1] as i32, qm[2] as i32, qm[3] as i32, qm[4] as i32, qm[5] as i32, qm[6] as i32, qm[7] as i32]);
    }
}
