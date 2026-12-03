//! Portable BLAS / LAPACK subset for the weight-space tools (`ws_edit.rs`).
//!
//! On macOS those tools call Apple Accelerate. Other platforms use these routines: the same
//! names and Fortran calling conventions, plain Rust, no external library. They are for offline
//! calibration (sizes up to about 2304 x 2304), so they are written for correctness: f64 inside,
//! threads only in `cblas_sgemm`.
//!
//!   cblas_sgemm   C = alpha * op(A) * op(B) + beta * C
//!   sposv_        solve A X = B, A symmetric positive definite (Cholesky)
//!   ssyevd_       eigenvalues and eigenvectors of a symmetric matrix (Householder + implicit QL)
//!   sgesdd_       singular value decomposition, jobz = 'A' (one-sided Jacobi)
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

const ROW_MAJOR: i32 = 101;
const TRANS: i32 = 112;

/// # Safety
/// `a`, `b`, `c` must point to matrices of the stated sizes and leading dimensions.
pub unsafe fn cblas_sgemm(order: i32, trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32, alpha: f32,
                          a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32) {
    let (m, n, k, lda, ldb, ldc) = (m as usize, n as usize, k as usize, lda as usize, ldb as usize, ldc as usize);
    // column-major C = op(A) op(B) is row-major C^T = op(B)^T op(A)^T with the roles swapped
    if order != ROW_MAJOR {
        cblas_sgemm(ROW_MAJOR, trans_b, trans_a, n as i32, m as i32, k as i32, alpha, b, ldb as i32, a, lda as i32, beta, c, ldc as i32);
        return;
    }
    let (ta, tb) = (trans_a == TRANS, trans_b == TRANS);
    // pack op(A) as [m][k] rows and op(B)^T as [n][k] rows so the inner loop is a contiguous dot product
    let mut pa = vec![0f32; m * k];
    for i in 0..m { for p in 0..k { pa[i * k + p] = if ta { *a.add(p * lda + i) } else { *a.add(i * lda + p) }; } }
    let mut pb = vec![0f32; n * k];
    for j in 0..n { for p in 0..k { pb[j * k + p] = if tb { *b.add(j * ldb + p) } else { *b.add(p * ldb + j) }; } }
    let nthreads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1).min(m.max(1));
    let rows_per = m.div_ceil(nthreads.max(1)).max(1);
    let cptr = c as usize;
    std::thread::scope(|sc| {
        for (ti, chunk) in pa.chunks(rows_per * k).enumerate() {
            let pb = &pb;
            sc.spawn(move || {
                let c = cptr as *mut f32;
                for (ri, arow) in chunk.chunks(k).enumerate() {
                    let i = ti * rows_per + ri;
                    for j in 0..n {
                        let brow = &pb[j * k..(j + 1) * k];
                        // 8 partial sums: lets the compiler vectorize and keeps the rounding error low
                        let mut acc = [0f32; 8];
                        let mut p = 0;
                        while p + 8 <= k {
                            for q in 0..8 { acc[q] += arow[p + q] * brow[p + q]; }
                            p += 8;
                        }
                        let mut s: f32 = acc.iter().sum();
                        while p < k { s += arow[p] * brow[p]; p += 1; }
                        let dst = c.add(i * ldc + j);
                        *dst = alpha * s + if beta == 0.0 { 0.0 } else { beta * *dst };
                    }
                }
            });
        }
    });
}

/// # Safety
/// Fortran `SPOSV`: column-major `a` (n x n, the `uplo` triangle is read) and `b` (n x nrhs).
pub unsafe fn sposv_(uplo: *const u8, n: *const i32, nrhs: *const i32, a: *mut f32, lda: *const i32, b: *mut f32, ldb: *const i32, info: *mut i32) {
    let (n, nrhs, lda, ldb) = (*n as usize, *nrhs as usize, *lda as usize, *ldb as usize);
    let upper = *uplo == b'U' || *uplo == b'u';
    // lower Cholesky factor L (row-major, f64) of the symmetric matrix
    let mut l = vec![0f64; n * n];
    for i in 0..n { for j in 0..=i {
        // element (i, j), i >= j: the lower triangle; with uplo = 'U' read its mirror (j, i)
        l[i * n + j] = if upper { *a.add(i * lda + j) } else { *a.add(j * lda + i) } as f64;
    } }
    for j in 0..n {
        let mut d = l[j * n + j];
        for p in 0..j { d -= l[j * n + p] * l[j * n + p]; }
        if !(d > 0.0) { *info = (j + 1) as i32; return; }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut s = l[i * n + j];
            for p in 0..j { s -= l[i * n + p] * l[j * n + p]; }
            l[i * n + j] = s / d;
        }
    }
    let mut x = vec![0f64; n];
    for r in 0..nrhs {
        for i in 0..n { x[i] = *b.add(r * ldb + i) as f64; }
        for i in 0..n { let mut s = x[i]; for p in 0..i { s -= l[i * n + p] * x[p]; } x[i] = s / l[i * n + i]; }
        for i in (0..n).rev() { let mut s = x[i]; for p in i + 1..n { s -= l[p * n + i] * x[p]; } x[i] = s / l[i * n + i]; }
        for i in 0..n { *b.add(r * ldb + i) = x[i] as f32; }
    }
    // LAPACK leaves the factor in `a`
    for i in 0..n { for j in 0..=i {
        let v = l[i * n + j] as f32;
        if upper { *a.add(i * lda + j) = v; } else { *a.add(j * lda + i) = v; }
    } }
    *info = 0;
}

/// Eigen decomposition of a symmetric matrix `a` (row-major n x n, f64). Returns eigenvalues in ascending order;
/// `a` is replaced by the eigenvectors, one per column.
fn sym_eig(a: &mut [f64], n: usize) -> Result<Vec<f64>, ()> {
    // Householder reduction to tridiagonal form (EISPACK tred2), then implicit QL (tql2)
    let mut d = vec![0f64; n];
    let mut e = vec![0f64; n];
    for i in (1..n).rev() {
        let l = i;      // columns 0..l
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 1 {
            for k in 0..l { scale += a[i * n + k].abs(); }
            if scale == 0.0 { e[i] = a[i * n + l - 1]; }
            else {
                for k in 0..l { a[i * n + k] /= scale; h += a[i * n + k] * a[i * n + k]; }
                let f = a[i * n + l - 1];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                a[i * n + l - 1] = f - g;
                let mut f2 = 0.0;
                for j in 0..l {
                    a[j * n + i] = a[i * n + j] / h;
                    let mut g2 = 0.0;
                    for k in 0..=j { g2 += a[j * n + k] * a[i * n + k]; }
                    for k in j + 1..l { g2 += a[k * n + j] * a[i * n + k]; }
                    e[j] = g2 / h;
                    f2 += e[j] * a[i * n + j];
                }
                let hh = f2 / (h + h);
                for j in 0..l {
                    let f3 = a[i * n + j];
                    let g3 = e[j] - hh * f3;
                    e[j] = g3;
                    for k in 0..=j { a[j * n + k] -= f3 * e[k] + g3 * a[i * n + k]; }
                }
            }
        } else { e[i] = a[i * n + l - 1]; }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i { g += a[i * n + k] * a[k * n + j]; }
                for k in 0..i { a[k * n + j] -= g * a[k * n + i]; }
            }
        }
        d[i] = a[i * n + i];
        a[i * n + i] = 1.0;
        for j in 0..i { a[j * n + i] = 0.0; a[i * n + j] = 0.0; }
    }
    for i in 1..n { e[i - 1] = e[i]; }
    e[n - 1] = 0.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd { break; }
                m += 1;
            }
            if m == l { break; }
            iter += 1;
            if iter > 60 { return Err(()); }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r.abs() } else { -r.abs() });
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut i = m;
            let mut underflow = false;
            while i > l {
                i -= 1;
                let mut f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 { d[i + 1] -= p; e[m] = 0.0; underflow = true; break; }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    f = a[k * n + i + 1];
                    a[k * n + i + 1] = s * a[k * n + i] + c * f;
                    a[k * n + i] = c * a[k * n + i] - s * f;
                }
            }
            if underflow { continue; }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    // ascending order
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&x, &y| d[x].partial_cmp(&d[y]).unwrap_or(std::cmp::Ordering::Equal));
    let old = a.to_vec();
    let w: Vec<f64> = idx.iter().map(|&i| d[i]).collect();
    for (c, &src) in idx.iter().enumerate() { for k in 0..n { a[k * n + c] = old[k * n + src]; } }
    Ok(w)
}

/// # Safety
/// Fortran `SSYEVD` with jobz = 'V' or 'N'. `lwork == -1` is a workspace query.
pub unsafe fn ssyevd_(jobz: *const u8, _uplo: *const u8, n: *const i32, a: *mut f32, lda: *const i32, w: *mut f32,
                      work: *mut f32, lwork: *const i32, iwork: *mut i32, liwork: *const i32, info: *mut i32) {
    if *lwork == -1 || *liwork == -1 {
        *work = 1.0;
        *iwork = 1;
        *info = 0;
        return;
    }
    let (n, lda) = (*n as usize, *lda as usize);
    let upper = *_uplo == b'U' || *_uplo == b'u';
    // symmetric: read the stored triangle (column-major element (r, c) is a[c * lda + r])
    let mut m = vec![0f64; n * n];
    for r in 0..n { for c in 0..n {
        let (i, j) = if (r <= c) == upper { (r, c) } else { (c, r) };
        m[r * n + c] = *a.add(j * lda + i) as f64;
    } }
    match sym_eig(&mut m, n) {
        Ok(ev) => {
            for i in 0..n { *w.add(i) = ev[i] as f32; }
            if *jobz == b'V' || *jobz == b'v' {
                for r in 0..n { for c in 0..n { *a.add(c * lda + r) = m[r * n + c] as f32; } }
            }
            *info = 0;
        }
        Err(()) => *info = 1,
    }
}

/// # Safety
/// Fortran `SGESDD` with jobz = 'A' (all of U and V^T), column-major. `lwork == -1` is a workspace query.
pub unsafe fn sgesdd_(jobz: *const u8, m: *const i32, n: *const i32, a: *mut f32, lda: *const i32, s: *mut f32, u: *mut f32, ldu: *const i32,
                      vt: *mut f32, ldvt: *const i32, work: *mut f32, lwork: *const i32, _iwork: *mut i32, info: *mut i32) {
    if *lwork == -1 { *work = 1.0; *info = 0; return; }
    let (m, n, lda, ldu, ldvt) = (*m as usize, *n as usize, *lda as usize, *ldu as usize, *ldvt as usize);
    if !(*jobz == b'A' || *jobz == b'a') || m != n { *info = -1; return; }
    // One-sided Jacobi on the columns of G (= A): G V = U S. `g` and `v` are stored by column.
    let mut g = vec![0f64; n * n];
    for c in 0..n { for r in 0..n { g[c * n + r] = *a.add(c * lda + r) as f64; } }
    let mut v = vec![0f64; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }
    let tol = 1e-13;
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                { let (cp, cq) = (&g[p * n..(p + 1) * n], &g[q * n..(q + 1) * n]);
                  for k in 0..n { alpha += cp[k] * cp[k]; beta += cq[k] * cq[k]; gamma += cp[k] * cq[k]; } }
                if gamma.abs() <= tol * (alpha * beta).sqrt() || gamma == 0.0 { continue; }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let t = if zeta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let sn = c * t;
                for mat in [&mut g, &mut v] {
                    for k in 0..n {
                        let (x, y) = (mat[p * n + k], mat[q * n + k]);
                        mat[p * n + k] = c * x - sn * y;
                        mat[q * n + k] = sn * x + c * y;
                    }
                }
            }
        }
        if !rotated { break; }
    }
    let mut sv: Vec<(f64, usize)> = (0..n).map(|c| (g[c * n..(c + 1) * n].iter().map(|x| x * x).sum::<f64>().sqrt(), c)).collect();
    sv.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    let smax = sv.first().map_or(0.0, |x| x.0);
    // U columns: normalized columns of G. Columns with a zero singular value are completed to an orthonormal basis.
    let mut ucols: Vec<Vec<f64>> = Vec::with_capacity(n);
    for (i, &(sig, c)) in sv.iter().enumerate() {
        *s.add(i) = sig as f32;
        let mut col: Vec<f64> = if sig > smax * 1e-12 && sig > 0.0 { g[c * n..(c + 1) * n].iter().map(|x| x / sig).collect() } else { vec![0.0; n] };
        if !(sig > smax * 1e-12 && sig > 0.0) {
            // Gram-Schmidt against the columns found so far, starting from unit vectors
            for e in 0..n {
                let mut cand = vec![0.0; n];
                cand[e] = 1.0;
                for prev in &ucols { let d: f64 = prev.iter().zip(&cand).map(|(x, y)| x * y).sum(); for k in 0..n { cand[k] -= d * prev[k]; } }
                let nrm = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
                if nrm > 1e-6 { for x in cand.iter_mut() { *x /= nrm; } col = cand; break; }
            }
        }
        ucols.push(col);
    }
    for (i, col) in ucols.iter().enumerate() {
        for r in 0..n { *u.add(i * ldu + r) = col[r] as f32; }
        let c = sv[i].1;
        for r in 0..n { *vt.add(r * ldvt + i) = v[c * n + r] as f32; }      // row i of V^T = column c of V
    }
    *info = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5 }).collect()
    }

    #[test]
    fn sgemm_matches_naive() {
        let (m, n, k) = (7, 5, 11);
        let a = rnd(k * m, 1);      // used transposed: [k][m]
        let b = rnd(k * n, 2);
        let mut c = vec![0f32; m * n];
        unsafe { cblas_sgemm(101, 112, 111, m as i32, n as i32, k as i32, 1.0, a.as_ptr(), m as i32, b.as_ptr(), n as i32, 0.0, c.as_mut_ptr(), n as i32); }
        for i in 0..m { for j in 0..n {
            let r: f32 = (0..k).map(|p| a[p * m + i] * b[p * n + j]).sum();
            assert!((r - c[i * n + j]).abs() < 1e-5);
        } }
    }

    #[test]
    fn sposv_solves() {
        let n = 12;
        let x = rnd(n * n, 3);
        let mut a = vec![0f32; n * n];
        for i in 0..n { for j in 0..n { a[i * n + j] = (0..n).map(|k| x[k * n + i] * x[k * n + j]).sum::<f32>() + if i == j { 1.0 } else { 0.0 }; } }
        let a0 = a.clone();
        let b0 = rnd(n * 2, 4);
        let mut b = b0.clone();
        let (ni, nrhs, mut info) = (n as i32, 2i32, 0i32);
        unsafe { sposv_(&b'U', &ni, &nrhs, a.as_mut_ptr(), &ni, b.as_mut_ptr(), &ni, &mut info); }
        assert_eq!(info, 0);
        for r in 0..2 { for i in 0..n {
            let v: f32 = (0..n).map(|j| a0[i * n + j] * b[r * n + j]).sum();
            assert!((v - b0[r * n + i]).abs() < 1e-3, "{v} {}", b0[r * n + i]);
        } }
    }

    #[test]
    fn ssyevd_decomposes() {
        let n = 16;
        let x = rnd(n * n, 5);
        let mut a = vec![0f32; n * n];
        for i in 0..n { for j in 0..n { a[i * n + j] = (0..n).map(|k| x[k * n + i] * x[k * n + j]).sum(); } }
        let a0 = a.clone();
        let mut w = vec![0f32; n];
        let (ni, mut info) = (n as i32, 0i32);
        let (mut work, mut iwork) = (vec![0f32; 4], vec![0i32; 4]);
        let (lw, liw) = (4i32, 4i32);
        unsafe { ssyevd_(&b'V', &b'U', &ni, a.as_mut_ptr(), &ni, w.as_mut_ptr(), work.as_mut_ptr(), &lw, iwork.as_mut_ptr(), &liw, &mut info); }
        assert_eq!(info, 0);
        for i in 1..n { assert!(w[i] >= w[i - 1]); }
        // A v = w v for every column
        for c in 0..n { for r in 0..n {
            let av: f32 = (0..n).map(|k| a0[r * n + k] * a[c * n + k]).sum();
            assert!((av - w[c] * a[c * n + r]).abs() < 2e-3, "col {c}: {av} vs {}", w[c] * a[c * n + r]);
        } }
    }

    #[test]
    fn sgesdd_reconstructs() {
        let n = 14;
        let a0 = rnd(n * n, 6);
        let mut a = a0.clone();
        let (mut s, mut u, mut vt) = (vec![0f32; n], vec![0f32; n * n], vec![0f32; n * n]);
        let (ni, mut info, lw) = (n as i32, 0i32, 8i32);
        let (mut work, mut iwork) = (vec![0f32; 8], vec![0i32; 8 * n]);
        unsafe { sgesdd_(&b'A', &ni, &ni, a.as_mut_ptr(), &ni, s.as_mut_ptr(), u.as_mut_ptr(), &ni, vt.as_mut_ptr(), &ni, work.as_mut_ptr(), &lw, iwork.as_mut_ptr(), &mut info); }
        assert_eq!(info, 0);
        for i in 1..n { assert!(s[i] <= s[i - 1]); }
        // column-major: A(r, c) = sum_k U(r, k) s_k VT(k, c)
        for c in 0..n { for r in 0..n {
            let v: f32 = (0..n).map(|k| u[k * n + r] * s[k] * vt[c * n + k]).sum();
            assert!((v - a0[c * n + r]).abs() < 1e-4, "{v} vs {}", a0[c * n + r]);
        } }
    }
}
