//! `libavutil/lls.c` + `lls.h` (release/9.1) port: the linear least squares
//! model used by LPC analysis.
//!
//! [`LLSModel`] mirrors the C struct (`covariance[36][36]`, `coeff[32][32]`,
//! `variance[32]`, `indep_count`). The C function pointers `update_lls` and
//! `evaluate_lls` become the methods [`LLSModel::update_lls`] and
//! [`LLSModel::evaluate_lls`]; the arch-specific `ff_init_lls_x86/riscv`
//! dispatch is not modeled (this crate uses the C reference kernels only).
//!
//! [`avpriv_solve_lls`] is a literal port of the Cholesky-style factorization
//! in `lls.c`. The C code aliases `factor` and `covar` into the same
//! `covariance` matrix with different row/column offsets; the port keeps the
//! exact index arithmetic (`factor[i][k] == covariance[1+i][k]`,
//! `covar[i][j] == covariance[1+i][1+j]`, `covar_y[i] == covariance[0][i]`)
//! while working on a local copy of the matrix, which is observationally
//! equivalent because the two views never overlap. The matrix is copied back
//! at the end so the in-place mutation of the C version is preserved.
//!
//! Limits: `indep_count` must stay below `MAX_VARS` (32); the C code
//! overruns the arrays otherwise, while the Rust indexing panics. `min_order`
//! is `unsigned short` upstream and `u16` here.

use crate::float_dsp::ff_scalarproduct_double_c;

/// `MAX_VARS` (`lls.h`).
pub const MAX_VARS: usize = 32;
/// `MAX_VARS_ALIGN` = `FFALIGN(MAX_VARS + 1, 4)` = 36.
pub const MAX_VARS_ALIGN: usize = (MAX_VARS + 1 + 3) & !3;

/// `LLSModel` (`lls.h`): the covariance matrix, the LPC coefficients per
/// order and the residual variance per order.
#[derive(Debug, Clone)]
pub struct LLSModel {
    /// `DECLARE_ALIGNED(32, double, covariance[MAX_VARS_ALIGN][MAX_VARS_ALIGN])`.
    pub covariance: [[f64; MAX_VARS_ALIGN]; MAX_VARS_ALIGN],
    /// `double coeff[MAX_VARS][MAX_VARS]`.
    pub coeff: [[f64; MAX_VARS]; MAX_VARS],
    /// `double variance[MAX_VARS]`.
    pub variance: [f64; MAX_VARS],
    /// `int indep_count`.
    pub indep_count: i32,
}

impl Default for LLSModel {
    fn default() -> Self {
        Self {
            covariance: [[0.0; MAX_VARS_ALIGN]; MAX_VARS_ALIGN],
            coeff: [[0.0; MAX_VARS]; MAX_VARS],
            variance: [0.0; MAX_VARS],
            indep_count: 0,
        }
    }
}

/// `update_lls()` (the C function pointer): add the outer product of `var`
/// to the covariance matrix. `var[0]` is the value to be predicted.
pub fn update_lls(m: &mut LLSModel, var: &[f64]) {
    for i in 0..=m.indep_count {
        for j in i..=m.indep_count {
            m.covariance[i as usize][j as usize] += var[i as usize] * var[j as usize];
        }
    }
}

/// `evaluate_lls()` (the C function pointer): inner product of the order-th
/// coefficient row with `param`.
pub fn evaluate_lls(m: &LLSModel, param: &[f64], order: i32) -> f64 {
    ff_scalarproduct_double_c(&m.coeff[order as usize], param, order as usize + 1)
}

impl LLSModel {
    /// `m->update_lls(m, var)`.
    pub fn update_lls(&mut self, var: &[f64]) {
        update_lls(self, var);
    }

    /// `m->evaluate_lls(m, var, order)`.
    pub fn evaluate_lls(&self, var: &[f64], order: i32) -> f64 {
        evaluate_lls(self, var, order)
    }
}

/// `avpriv_solve_lls()`: factor the covariance matrix and solve for the LPC
/// coefficients of every order in `min_order..indep_count`.
pub fn avpriv_solve_lls(m: &mut LLSModel, threshold: f64, min_order: u16) {
    let count = m.indep_count;
    // Local stand-in for the two overlapping C views into m->covariance.
    let mut cov = m.covariance;

    // factor[i][k] == cov[1 + i][k]; covar[i][j] == cov[1 + i][1 + j];
    // covar_y[i] == cov[0][i].
    for i in 0..count {
        for j in i..count {
            let mut sum = cov[(1 + i) as usize][(1 + j) as usize];

            for k in 0..i {
                sum -= cov[(1 + i) as usize][k as usize] * cov[(1 + j) as usize][k as usize];
            }

            if i == j {
                if sum < threshold {
                    sum = 1.0;
                }
                cov[(1 + i) as usize][i as usize] = sum.sqrt();
            } else {
                cov[(1 + j) as usize][i as usize] = sum / cov[(1 + i) as usize][i as usize];
            }
        }
    }

    for i in 0..count {
        let mut sum = cov[0][(i + 1) as usize];

        for k in 0..i {
            sum -= cov[(1 + i) as usize][k as usize] * m.coeff[0][k as usize];
        }

        m.coeff[0][i as usize] = sum / cov[(1 + i) as usize][i as usize];
    }

    for j in (min_order as i32..count).rev() {
        for i in (0..=j).rev() {
            let mut sum = m.coeff[0][i as usize];

            for k in i + 1..=j {
                sum -= cov[(1 + k) as usize][i as usize] * m.coeff[j as usize][k as usize];
            }

            m.coeff[j as usize][i as usize] = sum / cov[(1 + i) as usize][i as usize];
        }

        m.variance[j as usize] = cov[0][0];

        for i in 0..=j {
            let mut sum = m.coeff[j as usize][i as usize] * cov[(1 + i) as usize][(1 + i) as usize]
                - 2.0 * cov[0][(i + 1) as usize];

            for k in 0..i {
                sum +=
                    2.0 * m.coeff[j as usize][k as usize] * cov[(1 + k) as usize][(1 + i) as usize];
            }

            m.variance[j as usize] += m.coeff[j as usize][i as usize] * sum;
        }
    }

    // C mutated m->covariance through the factor view; keep that effect.
    m.covariance = cov;
}

/// `avpriv_init_lls()`: zero the model, record `indep_count` and install the
/// C reference `update_lls`/`evaluate_lls` kernels (methods in Rust).
pub fn avpriv_init_lls(m: &mut LLSModel, indep_count: i32) {
    *m = LLSModel::default();
    m.indep_count = indep_count;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_c() {
        // x86-64 C: 36*36*8 + 32*32*8 + 32*8 + 4 (+4 tail padding).
        assert_eq!(
            std::mem::size_of::<LLSModel>(),
            MAX_VARS_ALIGN * MAX_VARS_ALIGN * 8 + MAX_VARS * MAX_VARS * 8 + MAX_VARS * 8 + 8
        );
        assert_eq!(MAX_VARS_ALIGN, 36);
    }

    #[test]
    fn update_and_evaluate_bookkeeping() {
        let mut m = LLSModel::default();
        avpriv_init_lls(&mut m, 2);
        assert_eq!(m.indep_count, 2);
        assert!(m.covariance.iter().all(|row| row.iter().all(|&v| v == 0.0)));

        m.update_lls(&[1.0, 2.0, 3.0]);
        // Only the upper triangle i <= j <= indep_count is accumulated.
        assert_eq!(m.covariance[0][0], 1.0);
        assert_eq!(m.covariance[0][1], 2.0);
        assert_eq!(m.covariance[0][2], 3.0);
        assert_eq!(m.covariance[1][1], 4.0);
        assert_eq!(m.covariance[1][2], 6.0);
        assert_eq!(m.covariance[2][2], 9.0);
        assert_eq!(m.covariance[1][0], 0.0);

        m.coeff[1][0] = 0.5;
        m.coeff[1][1] = -1.5;
        m.coeff[1][2] = 2.0;
        let param = [1.0, 4.0, -2.0];
        assert_eq!(m.evaluate_lls(&param, 1), 0.5 * 1.0 + -1.5 * 4.0);
    }
}
