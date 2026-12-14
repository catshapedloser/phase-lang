pub mod autodiff;
pub mod contraction;
pub mod mpo_linear;
pub mod mps;

use std::ffi::c_void;
use std::fmt;

pub use autodiff::{
    IsingHamiltonian, MpoAdRegion, MpsVqeGradResult, VqeGate, VqeGateKind, mps_vqe_grad,
};
pub use contraction::{
    ContractionObjective, ContractionPlan, ContractionStep, einsum_f32, einsum_f64,
    plan_contraction,
};
pub use mpo_linear::{MpoCore, MpoLinear};
pub use mps::{C64, Mps, complex_qr, complex_svd};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorError {
    pub message: String,
}

impl TensorError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TensorError {}

pub(crate) mod ffi {
    use super::mps::C64;
    use std::ffi::c_void;

    #[repr(C)]
    pub struct PhaseRegionOpaque {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct PhaseMpsOpaque {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PhaseVqeGate {
        pub kind: i32,
        pub q0: usize,
        pub q1: usize,
        pub param_idx: i32,
    }

    #[repr(C)]
    pub struct PhaseIsingHam {
        pub n_qubits: usize,
        pub hx: *const f64,
        pub hz: *const f64,
        pub jzz: *const f64,
    }

    #[repr(C)]
    pub struct PhaseMpsAdResult {
        pub grads: *mut f64,
        pub n_params: usize,
        pub energy: f64,
        pub chi_psi: usize,
        pub chi_lam: usize,
        pub initial_trunc_err: f64,
        pub trunc_err: f64,
        pub fallback_triggered: bool,
        pub warning: [u8; 256],
    }

    unsafe extern "C" {
        pub fn phase_region_enter() -> *mut PhaseRegionOpaque;
        pub fn phase_region_alloc(
            r: *mut PhaseRegionOpaque,
            size: usize,
            align: usize,
        ) -> *mut c_void;
        pub fn phase_region_reset(r: *mut PhaseRegionOpaque);
        pub fn phase_region_exit(r: *mut PhaseRegionOpaque);

        pub fn phase_par_for(
            count: usize,
            ctx: *mut c_void,
            work: extern "C" fn(*mut c_void, usize),
        );

        pub fn phase_sme2_sgemm(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m: usize,
            n: usize,
            k: usize,
        );
        pub fn phase_sme2_dgemm(
            a: *const f64,
            b: *const f64,
            c: *mut f64,
            m: usize,
            n: usize,
            k: usize,
        );

        pub fn phase_tensor_sgemm_tn(
            trans_a: i32,
            trans_b: i32,
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m: usize,
            n: usize,
            k: usize,
        );
        pub fn phase_tensor_c64_qr(
            a: *const C64,
            m: usize,
            n: usize,
            q_out: *mut C64,
            r_out: *mut C64,
        ) -> i32;
        pub fn phase_tensor_c64_svd(
            a: *const C64,
            m: usize,
            n: usize,
            u_out: *mut C64,
            s_out: *mut f64,
            vt_out: *mut C64,
        ) -> i32;

        pub fn phase_mps_zeros(n_qubits: usize, max_chi: usize) -> *mut PhaseMpsOpaque;
        pub fn phase_mps_from_product(
            n_qubits: usize,
            max_chi: usize,
            qubit_states_2xn: *const C64,
        ) -> *mut PhaseMpsOpaque;
        pub fn phase_mps_from_bits(
            n_qubits: usize,
            max_chi: usize,
            bits: *const u8,
        ) -> *mut PhaseMpsOpaque;
        pub fn phase_mps_clone(mps: *const PhaseMpsOpaque) -> *mut PhaseMpsOpaque;
        pub fn phase_mps_free(mps: *mut PhaseMpsOpaque);
        pub fn phase_mps_move_center(mps: *mut PhaseMpsOpaque, target: usize);
        pub fn phase_mps_apply_1q(mps: *mut PhaseMpsOpaque, site: usize, u2x2: *const C64);
        pub fn phase_mps_apply_2q_svd(
            mps: *mut PhaseMpsOpaque,
            site: usize,
            u4x4: *const C64,
            chi_max: usize,
            eps_tol: f64,
        );
        pub fn phase_mps_apply_2q_pair(
            mps: *mut PhaseMpsOpaque,
            q0: usize,
            q1: usize,
            u4x4: *const C64,
            chi_max: usize,
            eps_tol: f64,
        );
        pub fn phase_mps_expectation_local(
            mps: *const PhaseMpsOpaque,
            site: usize,
            op2x2: *const C64,
        ) -> f64;
        pub fn phase_mps_exp_zz(mps: *const PhaseMpsOpaque, q0: usize, q1: usize) -> f64;
        pub fn phase_mps_bond_entropy(mps: *const PhaseMpsOpaque, bond: usize) -> f64;
        pub fn phase_mps_truncation_error(mps: *const PhaseMpsOpaque) -> f64;
        pub fn phase_mps_max_bond_dim(mps: *const PhaseMpsOpaque) -> usize;
        pub fn phase_mps_peak_bytes(mps: *const PhaseMpsOpaque) -> usize;
        pub fn phase_mps_inner_product(
            bra: *const PhaseMpsOpaque,
            ket: *const PhaseMpsOpaque,
        ) -> C64;
        pub fn phase_mps_to_dense(
            mps: *const PhaseMpsOpaque,
            out_amps: *mut C64,
            max_amps: usize,
        ) -> i32;

        pub fn phase_mps_vqe_grad(
            reg: *mut PhaseRegionOpaque,
            n_qubits: usize,
            chi_psi: usize,
            gates: *const PhaseVqeGate,
            n_gates: usize,
            theta: *const f64,
            n_params: usize,
            ham: *const PhaseIsingHam,
            out: *mut PhaseMpsAdResult,
        ) -> i32;
    }
}

/// Safe RAII wrapper around Phase's O(1)-drop slab arena (`phase_region_t`).
pub struct RegionArena {
    ptr: *mut ffi::PhaseRegionOpaque,
}

pub mod sealed {
    pub trait Sealed {}
}

/// Marker trait for POD types where an all-zero bit pattern is a valid value.
/// Sealed so external callers cannot unsafely implement it for non-zeroable types
/// like `NonZeroU64`, `bool`, or enums with non-zero discriminants.
pub unsafe trait Zeroable: Copy + sealed::Sealed {}

macro_rules! impl_zeroable {
    ($($t:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            unsafe impl Zeroable for $t {}
        )*
    };
}

impl_zeroable!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64);

impl sealed::Sealed for C64 {}
unsafe impl Zeroable for C64 {}

impl<T: Zeroable, const N: usize> sealed::Sealed for [T; N] {}
unsafe impl<T: Zeroable, const N: usize> Zeroable for [T; N] {}

impl RegionArena {
    pub fn enter() -> Result<Self, TensorError> {
        let ptr = unsafe { ffi::phase_region_enter() };
        if ptr.is_null() {
            Err(TensorError::new("phase_region_enter failed"))
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn raw(&self) -> *mut ffi::PhaseRegionOpaque {
        self.ptr
    }

    pub fn reset(&mut self) {
        unsafe { ffi::phase_region_reset(self.ptr) };
    }

    pub fn alloc_zeroed<T: Zeroable>(&self, len: usize) -> Result<&mut [T], TensorError> {
        let count = len.max(1);
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| TensorError::new("region alloc byte overflow"))?;
        let align = std::mem::align_of::<T>().max(128);
        let raw = unsafe { ffi::phase_region_alloc(self.ptr, bytes, align) };
        if raw.is_null() {
            return Err(TensorError::new("phase_region_alloc returned NULL"));
        }
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, bytes);
            Ok(std::slice::from_raw_parts_mut(raw as *mut T, len))
        }
    }

    pub fn alloc_default<T: Default + Copy>(&self, len: usize) -> Result<&mut [T], TensorError> {
        let count = len.max(1);
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| TensorError::new("region alloc byte overflow"))?;
        let align = std::mem::align_of::<T>().max(128);
        let raw = unsafe { ffi::phase_region_alloc(self.ptr, bytes, align) };
        if raw.is_null() {
            return Err(TensorError::new("phase_region_alloc returned NULL"));
        }
        let ptr = raw as *mut T;
        unsafe {
            for i in 0..len {
                std::ptr::write(ptr.add(i), T::default());
            }
            Ok(std::slice::from_raw_parts_mut(ptr, len))
        }
    }

    pub fn alloc_bytes(&self, bytes: usize, align: usize) -> Result<*mut c_void, TensorError> {
        let raw = unsafe { ffi::phase_region_alloc(self.ptr, bytes, align) };
        if raw.is_null() {
            Err(TensorError::new("phase_region_alloc returned NULL"))
        } else {
            Ok(raw)
        }
    }
}

impl Drop for RegionArena {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::phase_region_exit(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Dense row-major N-dimensional tensor `tensor<T>[dims]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<T> {
    dims: Vec<usize>,
    strides: Vec<usize>,
    data: Vec<T>,
}

fn compute_strides(dims: &[usize]) -> Result<(Vec<usize>, usize), TensorError> {
    let mut numel: usize = 1;
    for &d in dims {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| TensorError::new("tensor dimension product overflow"))?;
    }
    let mut strides = vec![1usize; dims.len()];
    let mut stride = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] = stride;
        stride = stride
            .checked_mul(dims[i].max(1))
            .ok_or_else(|| TensorError::new("tensor stride overflow"))?;
    }
    Ok((strides, numel))
}

impl<T: Clone + Default> Tensor<T> {
    pub fn zeros(dims: &[usize]) -> Result<Self, TensorError> {
        let (strides, numel) = compute_strides(dims)?;
        Ok(Self {
            dims: dims.to_vec(),
            strides,
            data: vec![T::default(); numel],
        })
    }

    pub fn from_vec(dims: &[usize], data: Vec<T>) -> Result<Self, TensorError> {
        let (strides, numel) = compute_strides(dims)?;
        if data.len() != numel {
            return Err(TensorError::new(format!(
                "data length {} does not match shape product {}",
                data.len(),
                numel
            )));
        }
        Ok(Self {
            dims: dims.to_vec(),
            strides,
            data,
        })
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn as_flat(&self) -> &[T] {
        &self.data
    }

    pub fn as_flat_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    pub fn reshape(&self, new_dims: &[usize]) -> Result<Self, TensorError> {
        let (strides, numel) = compute_strides(new_dims)?;
        if numel != self.data.len() {
            return Err(TensorError::new(format!(
                "cannot reshape {} elements into {:?}",
                self.data.len(),
                new_dims
            )));
        }
        Ok(Self {
            dims: new_dims.to_vec(),
            strides,
            data: self.data.clone(),
        })
    }

    pub fn reshape_in_place(&mut self, new_dims: &[usize]) -> Result<(), TensorError> {
        let (strides, numel) = compute_strides(new_dims)?;
        if numel != self.data.len() {
            return Err(TensorError::new(format!(
                "cannot reshape {} elements into {:?}",
                self.data.len(),
                new_dims
            )));
        }
        self.dims = new_dims.to_vec();
        self.strides = strides;
        Ok(())
    }

    pub fn get(&self, idx: &[usize]) -> Result<&T, TensorError> {
        if idx.len() != self.dims.len() {
            return Err(TensorError::new("rank mismatch in Tensor::get"));
        }
        let mut off = 0usize;
        for (k, &i) in idx.iter().enumerate() {
            if i >= self.dims[k] {
                return Err(TensorError::new("index out of bounds in Tensor::get"));
            }
            off += i * self.strides[k];
        }
        Ok(&self.data[off])
    }
}

impl Tensor<f32> {
    pub fn contract(&self, other: &Self, axes_a: &[usize], axes_b: &[usize]) -> Result<Self, TensorError> {
        contraction::contract_pair_f32(self, other, axes_a, axes_b)
    }
}

impl Tensor<f64> {
    pub fn contract(&self, other: &Self, axes_a: &[usize], axes_b: &[usize]) -> Result<Self, TensorError> {
        contraction::contract_pair_f64(self, other, axes_a, axes_b)
    }
}
