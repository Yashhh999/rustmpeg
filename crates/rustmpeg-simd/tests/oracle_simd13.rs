use rustmpeg_simd::g722dsp::{apply_qmf, apply_qmf_scalar};
use rustmpeg_simd::takdsp::{
    decorrelate_ls, decorrelate_ls_scalar, decorrelate_sf, decorrelate_sf_scalar, decorrelate_sm,
    decorrelate_sm_scalar, decorrelate_sr, decorrelate_sr_scalar,
};
use rustmpeg_simd::ttadsp::{filter_process, filter_process_scalar};

fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn fill_i16(buf: &mut [i16], seed: &mut u32) {
    for v in buf.iter_mut() {
        *v = xorshift32(seed) as i16;
    }
}

fn fill_i32(buf: &mut [i32], seed: &mut u32) {
    for v in buf.iter_mut() {
        *v = xorshift32(seed) as i32;
    }
}

#[test]
fn g722_qmf_scalar_vs_dispatch_exhaustive() {
    // Lane-position sensitivity: single non-zero at every position.
    for pos in 0..24 {
        let mut prev = [0i16; 24];
        prev[pos] = 1;
        let mut a = [0i32; 2];
        let mut b = [0i32; 2];
        apply_qmf_scalar(&prev, &mut a);
        apply_qmf(&prev, &mut b);
        assert_eq!(a, b, "pos={pos} +1");
        prev[pos] = -1;
        apply_qmf_scalar(&prev, &mut a);
        apply_qmf(&prev, &mut b);
        assert_eq!(a, b, "pos={pos} -1");
        prev[pos] = i16::MIN;
        apply_qmf_scalar(&prev, &mut a);
        apply_qmf(&prev, &mut b);
        assert_eq!(a, b, "pos={pos} min");
        prev[pos] = i16::MAX;
        apply_qmf_scalar(&prev, &mut a);
        apply_qmf(&prev, &mut b);
        assert_eq!(a, b, "pos={pos} max");
    }

    // Random patterns.
    let mut seed = 0x6722_1234u32;
    for _ in 0..2000 {
        let mut prev = [0i16; 24];
        fill_i16(&mut prev, &mut seed);
        let mut a = [0i32; 2];
        let mut b = [0i32; 2];
        apply_qmf_scalar(&prev, &mut a);
        apply_qmf(&prev, &mut b);
        assert_eq!(a, b, "random prev={prev:?}");
    }

    // Edge patterns.
    let patterns: &[[i16; 24]] = &[
        [0i16; 24],
        [i16::MAX; 24],
        [i16::MIN; 24],
        [1i16; 24],
        [-1i16; 24],
    ];
    for p in patterns {
        let mut a = [0i32; 2];
        let mut b = [0i32; 2];
        apply_qmf_scalar(p, &mut a);
        apply_qmf(p, &mut b);
        assert_eq!(a, b);
    }
}

fn run_tta_case(
    mut qm: [i32; 8],
    mut dx: [i32; 8],
    mut dl: [i32; 8],
    mut err: i32,
    inp: i32,
    shift: i32,
    round: i32,
) {
    let mut qm2 = qm;
    let mut dx2 = dx;
    let mut dl2 = dl;
    let mut err2 = err;
    let out_s = filter_process_scalar(&mut qm, &mut dx, &mut dl, &mut err, inp, shift, round);
    let out_d = filter_process(&mut qm2, &mut dx2, &mut dl2, &mut err2, inp, shift, round);
    assert_eq!(out_s, out_d, "out mismatch");
    assert_eq!(qm, qm2, "qm mismatch");
    assert_eq!(dx, dx2, "dx mismatch");
    assert_eq!(dl, dl2, "dl mismatch");
    assert_eq!(err, err2, "err mismatch");
}

#[test]
fn tta_filter_scalar_vs_dispatch_exhaustive() {
    // Fixed edge cases.
    run_tta_case([0; 8], [0; 8], [0; 8], 0, 0, 0, 0);
    run_tta_case([0; 8], [0; 8], [0; 8], 1, 12345, 4, 1 << 3);
    run_tta_case([0; 8], [0; 8], [0; 8], -1, -12345, 4, 1 << 3);
    run_tta_case(
        [i32::MAX; 8],
        [i32::MAX; 8],
        [i32::MAX; 8],
        1,
        i32::MIN,
        10,
        i32::MAX,
    );
    run_tta_case(
        [i32::MIN; 8],
        [i32::MIN; 8],
        [i32::MIN; 8],
        -1,
        i32::MAX,
        10,
        i32::MIN,
    );

    // Lane-position sensitivity in qm/dx/dl.
    for pos in 0..8 {
        let mut qm = [0i32; 8];
        let mut dx = [0i32; 8];
        let mut dl = [0i32; 8];
        qm[pos] = 1234567;
        dx[pos] = -7654321;
        dl[pos] = 99999;
        run_tta_case(qm, dx, dl, 1, 42, 5, 16);
        run_tta_case(qm, dx, dl, -1, 42, 5, 16);
    }

    // Randomized stateful sequence (mirrors real usage).
    let mut seed = 0x77A0_55AAu32;
    for shift in [0i32, 1, 4, 8, 10, 12] {
        let mut qm = [0i32; 8];
        let mut dx = [0i32; 8];
        let mut dl = [0i32; 8];
        let mut err = 0i32;
        let mut qm2 = qm;
        let mut dx2 = dx;
        let mut dl2 = dl;
        let mut err2 = err;
        for _ in 0..500 {
            let inp = xorshift32(&mut seed) as i32;
            let round = (1i32) << (shift.max(0));
            let o1 = filter_process_scalar(&mut qm, &mut dx, &mut dl, &mut err, inp, shift, round);
            let o2 = filter_process(&mut qm2, &mut dx2, &mut dl2, &mut err2, inp, shift, round);
            assert_eq!(o1, o2, "seq mismatch shift={shift}");
            assert_eq!(qm, qm2);
            assert_eq!(dx, dx2);
            assert_eq!(dl, dl2);
            assert_eq!(err, err2);
        }
    }
}

fn make_bufs(len: usize, seed: &mut u32) -> (Vec<i32>, Vec<i32>) {
    let mut a = vec![0i32; len];
    let mut b = vec![0i32; len];
    fill_i32(&mut a, seed);
    fill_i32(&mut b, seed);
    (a, b)
}

fn check_ls(len: usize, seed: &mut u32) {
    let (p1, mut p2) = make_bufs(len, seed);
    let mut p2_ref = p2.clone();
    // canaries
    let mut p2c = vec![0x55AA55AAu32 as i32; len + 8];
    let mut p2r = p2c.clone();
    p2c[4..4 + len].copy_from_slice(&p2);
    p2r[4..4 + len].copy_from_slice(&p2);
    decorrelate_ls_scalar(&p1, &mut p2_ref, len);
    decorrelate_ls(&p1, &mut p2c[4..4 + len], len);
    decorrelate_ls_scalar(&p1, &mut p2r[4..4 + len], len);
    assert_eq!(&p2c[4..4 + len], &p2_ref[..]);
    assert_eq!(&p2r[4..4 + len], &p2_ref[..]);
    assert_eq!(&p2c[..4], &[0x55AA55AAu32 as i32; 4]);
    assert_eq!(&p2c[4 + len..], &[0x55AA55AAu32 as i32; 4]);
}

fn check_sr(len: usize, seed: &mut u32) {
    let (p1, p2) = make_bufs(len, seed);
    let mut p1_ref = p1.clone();
    let mut p1c = vec![0x55AA55AAu32 as i32; len + 8];
    let mut p1r = p1c.clone();
    p1c[4..4 + len].copy_from_slice(&p1);
    p1r[4..4 + len].copy_from_slice(&p1);
    decorrelate_sr_scalar(&mut p1_ref, &p2, len);
    decorrelate_sr(&mut p1c[4..4 + len], &p2, len);
    decorrelate_sr_scalar(&mut p1r[4..4 + len], &p2, len);
    assert_eq!(&p1c[4..4 + len], &p1_ref[..]);
    assert_eq!(&p1r[4..4 + len], &p1_ref[..]);
    assert_eq!(&p1c[..4], &[0x55AA55AAu32 as i32; 4]);
    assert_eq!(&p1c[4 + len..], &[0x55AA55AAu32 as i32; 4]);
}

fn check_sm(len: usize, seed: &mut u32) {
    let (p1, p2) = make_bufs(len, seed);
    let mut p1_ref = p1.clone();
    let mut p2_ref = p2.clone();
    let mut p1d = p1;
    let mut p2d = p2;
    decorrelate_sm_scalar(&mut p1_ref, &mut p2_ref, len);
    decorrelate_sm(&mut p1d, &mut p2d, len);
    assert_eq!(p1d, p1_ref);
    assert_eq!(p2d, p2_ref);
}

fn check_sf(len: usize, dshift: i32, dfactor: i32, seed: &mut u32) {
    let (p1, p2) = make_bufs(len, seed);
    let mut p1_ref = p1.clone();
    let mut p1d = p1;
    decorrelate_sf_scalar(&mut p1_ref, &p2, len, dshift, dfactor);
    decorrelate_sf(&mut p1d, &p2, len, dshift, dfactor);
    assert_eq!(p1d, p1_ref, "sf mismatch len={len} dshift={dshift} dfactor={dfactor}");
}

#[test]
fn tak_decorrelate_scalar_vs_dispatch_exhaustive() {
    let mut seed = 0x7AC0_F00Du32;
    let lengths = [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 255];
    for &len in &lengths {
        check_ls(len, &mut seed);
        check_sr(len, &mut seed);
        check_sm(len, &mut seed);
        for &dshift in &[0, 1, 2, 7, 15, 16] {
            for &dfactor in &[-32768i32, -1, 0, 1, 127, 128, 32767] {
                check_sf(len, dshift, dfactor, &mut seed);
            }
        }
    }

    // Edge values
    for &len in &[1usize, 4, 8, 16, 17] {
        let p1 = vec![i32::MAX; len];
        let p2 = vec![i32::MIN; len];
        let mut a = p2.clone();
        let mut b = p2.clone();
        decorrelate_ls_scalar(&p1, &mut a, len);
        decorrelate_ls(&p1, &mut b, len);
        assert_eq!(a, b);

        let mut a = p1.clone();
        let mut b = p1.clone();
        decorrelate_sr_scalar(&mut a, &p2, len);
        decorrelate_sr(&mut b, &p2, len);
        assert_eq!(a, b);
    }
}


