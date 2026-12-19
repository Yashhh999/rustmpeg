//! `libavutil/pca.c` + `pca.h` (release/9.1) port: principal component
//! analysis (Jacobi eigenvalue iteration over a running covariance matrix).
//!
//! API mapping vs the C header:
//! * `struct PCA` is [`PCA`] with the exact C fields as public members
//!   (`count`, `n`, `covariance`, `mean`, `z`); the C flexible buffers become
//!   `Vec<f64>` of length `n` / `n*n`.
//! * `ff_pca_init(int n)` returns `Option<PCA>` for the C `NULL` (also for the
//!   `n <= 0` early exit and when the modelled `av_malloc*` limit is hit).
//! * `ff_pca_free(PCA *)` is `ff_pca_free(&mut Option<PCA>)`, clearing the
//!   handle like the other `*_free` helpers in this crate (`Drop` does the
//!   actual release).
//! * `ff_pca_add(PCA *, const double *v)` takes the vector as `&[f64]`.
//! * `ff_pca(PCA *, double *eigenvector, double *eigenvalue)` takes the two
//!   output arrays as `&mut [f64]` (each `n*n` / `n` long).
//!
//! The arithmetic is transcribed literally: same symmetric index scheme
//! (`j + i*n` for the lower triangle, mirrored into the upper), same `pass`
//! thresholds, same Jacobi rotation with `tau`, and the same in-place
//! selection sort when the off-diagonal mass reaches zero. Only the storage
//! changes (C pointers -> bounds-checked slices).

use crate::mem::av_max_alloc_get;

/// `struct PCA` (pca.c): accumulator for the mean and covariance.
#[derive(Clone, Debug, Default)]
pub struct PCA {
    /// Number of vectors added so far.
    pub count: i32,
    /// Dimension.
    pub n: i32,
    /// Covariance accumulator, `n*n`, lower triangle used and mirrored.
    pub covariance: Vec<f64>,
    /// Sum of the added vectors (becomes the mean in [`ff_pca`]).
    pub mean: Vec<f64>,
    /// Scratch for the implicit shifts.
    pub z: Vec<f64>,
}

/// `ff_pca_init()`: allocate a `PCA` for `n`-dimensional vectors; `None`
/// mirrors the C `NULL` for `n <= 0` or allocation failure.
pub fn ff_pca_init(n: i32) -> Option<PCA> {
    if n <= 0 {
        return None;
    }
    let nn = n as usize;
    let n_sq = nn.checked_mul(nn)?;
    // av_mallocz/av_calloc/av_malloc_array all fail above av_max_alloc.
    let max = av_max_alloc_get();
    if nn.checked_mul(core::mem::size_of::<f64>())? > max
        || n_sq.checked_mul(core::mem::size_of::<f64>())? > max
    {
        return None;
    }
    Some(PCA {
        count: 0,
        n,
        covariance: vec![0.0; n_sq],
        mean: vec![0.0; nn],
        z: vec![0.0; nn],
    })
}

/// `ff_pca_free()`: release the handle (C `av_freep` on every member).
pub fn ff_pca_free(pca: &mut Option<PCA>) {
    *pca = None;
}

/// `ff_pca_add()`: fold one observation into the running sums.
///
/// Trap: like C, `v` must hold at least `pca.n` values (a short slice panics
/// instead of reading out of bounds).
pub fn ff_pca_add(pca: &mut PCA, v: &[f64]) {
    let n = pca.n as usize;
    assert!(v.len() >= n, "ff_pca_add: vector shorter than n");
    for i in 0..n {
        pca.mean[i] += v[i];
        for j in i..n {
            pca.covariance[j + i * n] += v[i] * v[j];
        }
    }
    pca.count += 1;
}

/// The `ROTATE` macro of pca.c: one Jacobi rotation of the pair
/// `(a[j + i*n], a[l + k*n])`.
#[allow(clippy::too_many_arguments)] // the C macro takes the same six operands
#[inline]
fn rotate(a: &mut [f64], n: usize, i: usize, j: usize, k: usize, l: usize, s: f64, tau: f64) {
    let g = a[j + i * n];
    let h = a[l + k * n];
    a[j + i * n] = g - s * (h + g * tau);
    a[l + k * n] = h + s * (g - h * tau);
}

/// `ff_pca()`: diagonalise the accumulated covariance.
///
/// Returns the number of Jacobi sweeps needed, or -1 when the 50-sweep limit
/// is hit (upstream behavior). `eigenvector` must be `n*n` and `eigenvalue`
/// `n` elements.
#[allow(clippy::needless_range_loop)] // index arithmetic is the C algorithm
pub fn ff_pca(pca: &mut PCA, eigenvector: &mut [f64], eigenvalue: &mut [f64]) -> i32 {
    let n = pca.n as usize;
    let mut k = 0usize;

    for e in eigenvector.iter_mut().take(n * n) {
        *e = 0.0;
    }

    for j in 0..n {
        pca.mean[j] /= pca.count as f64;
        eigenvector[j + j * n] = 1.0;
        for i in 0..=j {
            pca.covariance[j + i * n] /= pca.count as f64;
            pca.covariance[j + i * n] -= pca.mean[i] * pca.mean[j];
            pca.covariance[i + j * n] = pca.covariance[j + i * n];
        }
        eigenvalue[j] = pca.covariance[j + j * n];
        pca.z[j] = 0.0;
    }

    for pass in 0..50i32 {
        let mut sum = 0.0;

        for i in 0..n {
            for j in i + 1..n {
                sum += pca.covariance[j + i * n].abs();
            }
        }

        if sum == 0.0 {
            for i in 0..n {
                let mut maxvalue = -1.0;
                for j in i..n {
                    if eigenvalue[j] > maxvalue {
                        maxvalue = eigenvalue[j];
                        k = j;
                    }
                }
                eigenvalue[k] = eigenvalue[i];
                eigenvalue[i] = maxvalue;
                for j in 0..n {
                    eigenvector.swap(k + j * n, i + j * n);
                }
            }
            return pass;
        }

        for i in 0..n {
            for j in i + 1..n {
                let covar = pca.covariance[j + i * n];

                // FIXME why pass < 3 (upstream comment)
                if pass < 3 && covar.abs() < sum / (5.0 * (n * n) as f64) {
                    continue;
                }
                if covar.abs() == 0.0 {
                    // FIXME should not be needed (upstream comment)
                    continue;
                }
                if pass >= 3
                    && ((eigenvalue[j] + pca.z[j]) / covar).abs() > ((1i64 << 32) as f64)
                    && ((eigenvalue[i] + pca.z[i]) / covar).abs() > ((1i64 << 32) as f64)
                {
                    pca.covariance[j + i * n] = 0.0;
                    continue;
                }

                let h = (eigenvalue[j] + pca.z[j]) - (eigenvalue[i] + pca.z[i]);
                let theta = 0.5 * h / covar;
                let mut t = 1.0 / (theta.abs() + (1.0 + theta * theta).sqrt());
                if theta < 0.0 {
                    t = -t;
                }

                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);
                pca.z[i] -= t * covar;
                pca.z[j] += t * covar;

                for kk in 0..n {
                    if kk != i && kk != j {
                        rotate(
                            &mut pca.covariance,
                            n,
                            kk.min(i),
                            kk.max(i),
                            kk.min(j),
                            kk.max(j),
                            s,
                            tau,
                        );
                    }
                    rotate(eigenvector, n, kk, i, kk, j, s, tau);
                }
                pca.covariance[j + i * n] = 0.0;
            }
        }
        for i in 0..n {
            eigenvalue[i] += pca.z[i];
            pca.z[i] = 0.0;
        }
    }

    -1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_rejects_nonpositive() {
        assert!(ff_pca_init(0).is_none());
        assert!(ff_pca_init(-3).is_none());
        let p = ff_pca_init(4).expect("pca");
        assert_eq!(p.n, 4);
        assert_eq!((p.count, p.mean.len(), p.covariance.len(), p.z.len()), (0, 4, 16, 4));
        assert!(p.mean.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn free_clears_handle() {
        let mut p = ff_pca_init(2);
        assert!(p.is_some());
        ff_pca_free(&mut p);
        assert!(p.is_none());
    }

    #[test]
    fn add_and_diagonalise_identity_covariance() {
        let mut p = ff_pca_init(2).expect("pca");
        // Two identical axes -> covariance is the identity, eigenvalues 1, 1.
        for _ in 0..4 {
            ff_pca_add(&mut p, &[1.0, 0.0]);
            ff_pca_add(&mut p, &[0.0, 1.0]);
        }
        assert_eq!(p.count, 8);
        let mut eigenvector = [0.0; 4];
        let mut eigenvalue = [0.0; 2];
        let sweeps = ff_pca(&mut p, &mut eigenvector, &mut eigenvalue);
        assert!(sweeps >= 0);
        // covariance [[0.25,-0.25],[-0.25,0.25]] -> eigenvalues 0.5 and 0,
        // sorted descending.
        assert!((eigenvalue[0] - 0.5).abs() < 1e-12);
        assert!(eigenvalue[1].abs() < 1e-12);
    }
}
