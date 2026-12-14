use crate::{TensorError, ffi};

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    #[inline]
    pub fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

/// Scale-safe Complex Householder QR for row-major `A` (`m x n`).
/// Returns thin `(Q: m x r, R: r x n)` with `r = min(m, n)`.
pub fn complex_qr(a: &[C64], m: usize, n: usize) -> Result<(Vec<C64>, Vec<C64>), TensorError> {
    if a.len() != m * n {
        return Err(TensorError::new("complex_qr: input length mismatch"));
    }
    if m == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let r = m.min(n);
    let mut q = vec![C64::ZERO; m * r];
    let mut r_mat = vec![C64::ZERO; r * n];
    let rc = unsafe {
        ffi::phase_tensor_c64_qr(a.as_ptr(), m, n, q.as_mut_ptr(), r_mat.as_mut_ptr())
    };
    if rc != 0 {
        return Err(TensorError::new("phase_tensor_c64_qr failed"));
    }
    Ok((q, r_mat))
}

/// Scale-safe One-sided Complex Jacobi SVD for row-major `A` (`m x n`).
/// Returns `(U: m x r, S: r, Vt: r x n)` with `r = min(m, n)`.
pub fn complex_svd(
    a: &[C64],
    m: usize,
    n: usize,
) -> Result<(Vec<C64>, Vec<f64>, Vec<C64>), TensorError> {
    if a.len() != m * n {
        return Err(TensorError::new("complex_svd: input length mismatch"));
    }
    if m == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let r = m.min(n);
    let mut u = vec![C64::ZERO; m * r];
    let mut s = vec![0.0f64; r];
    let mut vt = vec![C64::ZERO; r * n];
    let rc = unsafe {
        ffi::phase_tensor_c64_svd(
            a.as_ptr(),
            m,
            n,
            u.as_mut_ptr(),
            s.as_mut_ptr(),
            vt.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(TensorError::new("phase_tensor_c64_svd failed"));
    }
    Ok((u, s, vt))
}

/// Mixed-Canonical Matrix Product State `mps<Complex<f64>>[N; chi]`.
pub struct Mps {
    raw: *mut ffi::PhaseMpsOpaque,
    n_qubits: usize,
    max_chi: usize,
}

unsafe impl Send for Mps {}
unsafe impl Sync for Mps {}

impl Mps {
    pub fn zeros(n_qubits: usize, max_chi: usize) -> Result<Self, TensorError> {
        if n_qubits == 0 || max_chi == 0 {
            return Err(TensorError::new("Mps::zeros requires n_qubits >= 1 and max_chi >= 1"));
        }
        let raw = unsafe { ffi::phase_mps_zeros(n_qubits, max_chi) };
        if raw.is_null() {
            return Err(TensorError::new("phase_mps_zeros failed"));
        }
        Ok(Self {
            raw,
            n_qubits,
            max_chi,
        })
    }

    pub fn from_product(
        n_qubits: usize,
        max_chi: usize,
        state: &[[C64; 2]],
    ) -> Result<Self, TensorError> {
        if n_qubits == 0 || max_chi == 0 {
            return Err(TensorError::new(
                "Mps::from_product requires n_qubits >= 1 and max_chi >= 1",
            ));
        }
        if state.len() != n_qubits {
            return Err(TensorError::new(format!(
                "Mps::from_product expected {n_qubits} qubit states, got {}",
                state.len()
            )));
        }
        let flat: Vec<C64> = state.iter().flat_map(|pair| pair.iter().copied()).collect();
        let raw = unsafe { ffi::phase_mps_from_product(n_qubits, max_chi, flat.as_ptr()) };
        if raw.is_null() {
            return Err(TensorError::new("phase_mps_from_product failed"));
        }
        Ok(Self {
            raw,
            n_qubits,
            max_chi,
        })
    }

    pub fn from_bits(
        n_qubits: usize,
        max_chi: usize,
        bits: &[u8],
    ) -> Result<Self, TensorError> {
        if n_qubits == 0 || max_chi == 0 {
            return Err(TensorError::new("Mps::from_bits requires n_qubits >= 1 and max_chi >= 1"));
        }
        if bits.len() != n_qubits {
            return Err(TensorError::new("Mps::from_bits length mismatch"));
        }
        let raw = unsafe { ffi::phase_mps_from_bits(n_qubits, max_chi, bits.as_ptr()) };
        if raw.is_null() {
            return Err(TensorError::new("phase_mps_from_bits failed"));
        }
        Ok(Self {
            raw,
            n_qubits,
            max_chi,
        })
    }

    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    pub fn configured_max_chi(&self) -> usize {
        self.max_chi
    }

    pub fn move_center(&mut self, target: usize) -> Result<(), TensorError> {
        if target >= self.n_qubits {
            return Err(TensorError::new("move_center: target qubit out of bounds"));
        }
        unsafe { ffi::phase_mps_move_center(self.raw, target) };
        Ok(())
    }

    pub fn apply_1q(&mut self, site: usize, u2x2: [[C64; 2]; 2]) -> Result<(), TensorError> {
        if site >= self.n_qubits {
            return Err(TensorError::new("apply_1q: site out of bounds"));
        }
        let flat = [u2x2[0][0], u2x2[0][1], u2x2[1][0], u2x2[1][1]];
        unsafe { ffi::phase_mps_apply_1q(self.raw, site, flat.as_ptr()) };
        Ok(())
    }

    pub fn apply_2q_svd(
        &mut self,
        site: usize,
        u4x4: &[[C64; 4]; 4],
        chi_max: usize,
        eps_tol: f64,
    ) -> Result<(), TensorError> {
        if site + 1 >= self.n_qubits {
            return Err(TensorError::new("apply_2q_svd: site + 1 out of bounds"));
        }
        let mut flat = [C64::ZERO; 16];
        for r in 0..4 {
            for c in 0..4 {
                flat[r * 4 + c] = u4x4[r][c];
            }
        }
        let eff_chi = if chi_max == 0 { self.max_chi } else { chi_max };
        unsafe {
            ffi::phase_mps_apply_2q_svd(self.raw, site, flat.as_ptr(), eff_chi, eps_tol);
        }
        Ok(())
    }

    pub fn apply_2q_pair(
        &mut self,
        q0: usize,
        q1: usize,
        u4x4: &[[C64; 4]; 4],
        chi_max: usize,
        eps_tol: f64,
    ) -> Result<(), TensorError> {
        if q0 >= self.n_qubits || q1 >= self.n_qubits || q0 == q1 {
            return Err(TensorError::new("apply_2q_pair: invalid qubit indices"));
        }
        let mut flat = [C64::ZERO; 16];
        for r in 0..4 {
            for c in 0..4 {
                flat[r * 4 + c] = u4x4[r][c];
            }
        }
        let eff_chi = if chi_max == 0 { self.max_chi } else { chi_max };
        unsafe {
            ffi::phase_mps_apply_2q_pair(self.raw, q0, q1, flat.as_ptr(), eff_chi, eps_tol);
        }
        Ok(())
    }

    pub fn expectation_local(&self, site: usize, op2x2: [[C64; 2]; 2]) -> Result<f64, TensorError> {
        if site >= self.n_qubits {
            return Err(TensorError::new("expectation_local: site out of bounds"));
        }
        let flat = [op2x2[0][0], op2x2[0][1], op2x2[1][0], op2x2[1][1]];
        Ok(unsafe { ffi::phase_mps_expectation_local(self.raw, site, flat.as_ptr()) })
    }

    pub fn exp_zz(&self, q0: usize, q1: usize) -> Result<f64, TensorError> {
        if q0 >= self.n_qubits || q1 >= self.n_qubits {
            return Err(TensorError::new("exp_zz: qubit index out of bounds"));
        }
        Ok(unsafe { ffi::phase_mps_exp_zz(self.raw, q0, q1) })
    }

    pub fn bond_entropy(&self, bond: usize) -> Result<f64, TensorError> {
        if bond + 1 >= self.n_qubits {
            return Err(TensorError::new("bond_entropy: bond index out of bounds"));
        }
        Ok(unsafe { ffi::phase_mps_bond_entropy(self.raw, bond) })
    }

    pub fn truncation_error(&self) -> f64 {
        unsafe { ffi::phase_mps_truncation_error(self.raw) }
    }

    pub fn max_bond_dim(&self) -> usize {
        unsafe { ffi::phase_mps_max_bond_dim(self.raw) }
    }

    pub fn peak_bytes(&self) -> usize {
        unsafe { ffi::phase_mps_peak_bytes(self.raw) }
    }

    pub fn inner_product(&self, other: &Self) -> Result<C64, TensorError> {
        if self.n_qubits != other.n_qubits {
            return Err(TensorError::new("inner_product: qubit count mismatch"));
        }
        Ok(unsafe { ffi::phase_mps_inner_product(self.raw, other.raw) })
    }

    pub fn to_dense(&self) -> Result<Vec<C64>, TensorError> {
        if self.n_qubits > 20 {
            return Err(TensorError::new(format!(
                "Mps::to_dense capped at N <= 20 (got N={})",
                self.n_qubits
            )));
        }
        let len = 1usize << self.n_qubits;
        let mut out = vec![C64::ZERO; len];
        let rc = unsafe { ffi::phase_mps_to_dense(self.raw, out.as_mut_ptr(), len) };
        if rc != 0 {
            return Err(TensorError::new("phase_mps_to_dense failed"));
        }
        Ok(out)
    }
}

impl Clone for Mps {
    fn clone(&self) -> Self {
        let raw = unsafe { ffi::phase_mps_clone(self.raw) };
        assert!(!raw.is_null(), "phase_mps_clone returned NULL");
        Self {
            raw,
            n_qubits: self.n_qubits,
            max_chi: self.max_chi,
        }
    }
}

impl Drop for Mps {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::phase_mps_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

pub fn gate_h() -> [[C64; 2]; 2] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    [
        [C64::new(s, 0.0), C64::new(s, 0.0)],
        [C64::new(s, 0.0), C64::new(-s, 0.0)],
    ]
}

pub fn gate_x() -> [[C64; 2]; 2] {
    [[C64::ZERO, C64::ONE], [C64::ONE, C64::ZERO]]
}

pub fn gate_z() -> [[C64; 2]; 2] {
    [[C64::ONE, C64::ZERO], [C64::ZERO, C64::new(-1.0, 0.0)]]
}

pub fn gate_rx(theta: f64) -> [[C64; 2]; 2] {
    let (s, c) = (0.5 * theta).sin_cos();
    [
        [C64::new(c, 0.0), C64::new(0.0, -s)],
        [C64::new(0.0, -s), C64::new(c, 0.0)],
    ]
}

pub fn gate_ry(theta: f64) -> [[C64; 2]; 2] {
    let (s, c) = (0.5 * theta).sin_cos();
    [
        [C64::new(c, 0.0), C64::new(-s, 0.0)],
        [C64::new(s, 0.0), C64::new(c, 0.0)],
    ]
}

pub fn gate_rz(theta: f64) -> [[C64; 2]; 2] {
    let (s, c) = (0.5 * theta).sin_cos();
    [
        [C64::new(c, -s), C64::ZERO],
        [C64::ZERO, C64::new(c, s)],
    ]
}

pub fn gate_cnot() -> [[C64; 4]; 4] {
    let mut g = [[C64::ZERO; 4]; 4];
    g[0][0] = C64::ONE;
    g[1][1] = C64::ONE;
    g[2][3] = C64::ONE;
    g[3][2] = C64::ONE;
    g
}

pub fn gate_cz() -> [[C64; 4]; 4] {
    let mut g = [[C64::ZERO; 4]; 4];
    g[0][0] = C64::ONE;
    g[1][1] = C64::ONE;
    g[2][2] = C64::ONE;
    g[3][3] = C64::new(-1.0, 0.0);
    g
}

pub fn gate_rzz(theta: f64) -> [[C64; 4]; 4] {
    let (s, c) = (0.5 * theta).sin_cos();
    let mut g = [[C64::ZERO; 4]; 4];
    g[0][0] = C64::new(c, -s);
    g[1][1] = C64::new(c, s);
    g[2][2] = C64::new(c, s);
    g[3][3] = C64::new(c, -s);
    g
}
