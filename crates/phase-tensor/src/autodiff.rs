use crate::mpo_linear::MpoLinear;
use crate::{RegionArena, TensorError, ffi};
use std::ffi::{CStr, c_void};

/// Region-scoped arena for zero-allocation reverse-mode AD through `MpoLinear`.
/// Allocates activation tape (`H_3, H_2, H_1`) and worker scratch inside a `phase_region_t`.
pub struct MpoAdRegion {
    arena: RegionArena,
    pub h3: Vec<f32>,
    pub h2: Vec<f32>,
    pub h1: Vec<f32>,
    pub work_a: Vec<f32>,
    pub work_b: Vec<f32>,
    pub dw_partials: Vec<f32>,
}

impl Default for MpoAdRegion {
    fn default() -> Self {
        Self::new()
    }
}

impl MpoAdRegion {
    pub fn new() -> Self {
        Self {
            arena: RegionArena::enter().expect("phase_region_enter failed"),
            h3: Vec::new(),
            h2: Vec::new(),
            h1: Vec::new(),
            work_a: Vec::new(),
            work_b: Vec::new(),
            dw_partials: Vec::new(),
        }
    }

    pub fn ensure_capacity(&mut self, mpo: &MpoLinear, batch: usize) {
        let d_tot = mpo.d_tot();
        let r3 = mpo.cores[3].r_in;
        let r2 = mpo.cores[2].r_in;
        let r1 = mpo.cores[1].r_in;
        let max_r = mpo
            .cores
            .iter()
            .map(|c| c.r_in.max(c.r_out))
            .max()
            .unwrap_or(1);
        let chunks = if batch < 4 { 1 } else { 16usize.min(batch) };
        let max_b = batch.div_ceil(chunks.max(1));
        let work_need = chunks * max_b * d_tot * max_r;
        let params = mpo.total_params();

        if self.h3.len() < batch * d_tot * r3 {
            self.h3.resize(batch * d_tot * r3, 0.0);
        }
        if self.h2.len() < batch * d_tot * r2 {
            self.h2.resize(batch * d_tot * r2, 0.0);
        }
        if self.h1.len() < batch * d_tot * r1 {
            self.h1.resize(batch * d_tot * r1, 0.0);
        }
        if self.work_a.len() < work_need {
            self.work_a.resize(work_need, 0.0);
        }
        if self.work_b.len() < work_need {
            self.work_b.resize(work_need, 0.0);
        }
        if self.dw_partials.len() < chunks * params {
            self.dw_partials.resize(chunks * params, 0.0);
        }
    }

    pub fn tape_bytes(&self, mpo: &MpoLinear, batch: usize) -> usize {
        let d_tot = mpo.d_tot();
        let r_sum = mpo.cores[3].r_in + mpo.cores[2].r_in + mpo.cores[1].r_in;
        batch * d_tot * r_sum * std::mem::size_of::<f32>()
    }

    pub fn arena(&self) -> &RegionArena {
        &self.arena
    }

    pub fn reset_arena(&mut self) {
        self.arena.reset();
    }
}

fn forward_with_tape_slice(
    mpo: &MpoLinear,
    x: &[f32],
    y: &mut [f32],
    h3: &mut [f32],
    h2: &mut [f32],
    h1: &mut [f32],
    batch: usize,
    work_a: &mut [f32],
) {
    let d_tot = mpo.d_tot();
    let mut out_suffix = 1usize;
    let mut in_rem = d_tot;

    for k in (0..4).rev() {
        let core = &mpo.cores[k];
        let in_k = core.in_d;
        let out_k = core.out_d;
        let r_in = core.r_in;
        let r_out = core.r_out;
        let in_prefix = in_rem / in_k;

        let m_rows = batch * out_suffix * in_prefix;
        let k_dim = in_k * r_out;
        let n_dim = out_k * r_in;

        let src_ptr = match k {
            3 => x.as_ptr(),
            2 => h3.as_ptr(),
            1 => h2.as_ptr(),
            0 => h1.as_ptr(),
            _ => unreachable!(),
        };
        unsafe {
            ffi::phase_sme2_sgemm(
                src_ptr,
                core.w_rtl.as_ptr(),
                work_a.as_mut_ptr(),
                m_rows,
                n_dim,
                k_dim,
            );
        }

        let dst_slice: &mut [f32] = match k {
            3 => h3,
            2 => h2,
            1 => h1,
            0 => y,
            _ => unreachable!(),
        };
        let chunk_span = in_prefix * r_in;
        if r_in == 1 && in_prefix == 1 {
            for b in 0..batch {
                let sb = b * out_suffix * out_k;
                let db = b * out_k * out_suffix;
                for os in 0..out_suffix {
                    let srow = &work_a[sb + os * out_k..sb + (os + 1) * out_k];
                    for ok in 0..out_k {
                        dst_slice[db + ok * out_suffix + os] = srow[ok];
                    }
                }
            }
        } else {
            for b in 0..batch {
                let sb = b * out_suffix * in_prefix * out_k * r_in;
                let db = b * out_k * out_suffix * chunk_span;
                for os in 0..out_suffix {
                    for ip in 0..in_prefix {
                        let sbase = sb + (os * in_prefix + ip) * out_k * r_in;
                        for ok in 0..out_k {
                            let dbase = db + (ok * out_suffix + os) * chunk_span + ip * r_in;
                            let s0 = sbase + ok * r_in;
                            dst_slice[dbase..dbase + r_in].copy_from_slice(&work_a[s0..s0 + r_in]);
                        }
                    }
                }
            }
        }

        out_suffix *= out_k;
        in_rem = in_prefix;
    }
}

fn backward_slice(
    mpo: &MpoLinear,
    x: &[f32],
    dy: &[f32],
    h3: &[f32],
    h2: &[f32],
    h1: &[f32],
    dx: &mut [f32],
    dw_packed: &mut [f32],
    batch: usize,
    dz_buf: &mut [f32],
    dh_buf: &mut [f32],
) {
    let [d0, d1, d2, d3] = mpo.dims;
    let out_suffixes = [d1 * d2 * d3, d2 * d3, d3, 1];
    let in_prefixes = [1, d0, d0 * d1, d0 * d1 * d2];

    let mut dw_off = 0usize;
    for k in 0..4 {
        let core = &mpo.cores[k];
        let in_k = core.in_d;
        let out_k = core.out_d;
        let r_in = core.r_in;
        let r_out = core.r_out;
        let out_suffix = out_suffixes[k];
        let in_prefix = in_prefixes[k];

        let m_rows = batch * out_suffix * in_prefix;
        let k_dim = in_k * r_out;
        let n_dim = out_k * r_in;

        let dh_in: &[f32] = if k == 0 {
            dy
        } else {
            &dh_buf[..m_rows * n_dim]
        };
        let chunk_span = in_prefix * r_in;
        if r_in == 1 && in_prefix == 1 {
            for b in 0..batch {
                let sb = b * out_k * out_suffix;
                let db = b * out_suffix * out_k;
                for os in 0..out_suffix {
                    let drow = &mut dz_buf[db + os * out_k..db + (os + 1) * out_k];
                    for ok in 0..out_k {
                        drow[ok] = dh_in[sb + ok * out_suffix + os];
                    }
                }
            }
        } else {
            for b in 0..batch {
                let sb = b * out_k * out_suffix * chunk_span;
                let db = b * out_suffix * in_prefix * out_k * r_in;
                for os in 0..out_suffix {
                    for ip in 0..in_prefix {
                        let dbase = db + (os * in_prefix + ip) * out_k * r_in;
                        for ok in 0..out_k {
                            let sbase = sb + (ok * out_suffix + os) * chunk_span + ip * r_in;
                            let d0_off = dbase + ok * r_in;
                            dz_buf[d0_off..d0_off + r_in]
                                .copy_from_slice(&dh_in[sbase..sbase + r_in]);
                        }
                    }
                }
            }
        }

        let h_next_ptr = match k {
            0 => h1.as_ptr(),
            1 => h2.as_ptr(),
            2 => h3.as_ptr(),
            3 => x.as_ptr(),
            _ => unreachable!(),
        };
        let dw_len = k_dim * n_dim;
        let dw_ptr = unsafe { dw_packed.as_mut_ptr().add(dw_off) };
        unsafe {
            ffi::phase_tensor_sgemm_tn(
                1,
                0,
                h_next_ptr,
                dz_buf.as_ptr(),
                dw_ptr,
                k_dim,
                n_dim,
                m_rows,
            );
        }
        dw_off += dw_len;

        let dh_out_ptr = if k == 3 {
            dx.as_mut_ptr()
        } else {
            dh_buf.as_mut_ptr()
        };
        unsafe {
            ffi::phase_tensor_sgemm_tn(
                0,
                1,
                dz_buf.as_ptr(),
                core.w_rtl.as_ptr(),
                dh_out_ptr,
                m_rows,
                k_dim,
                n_dim,
            );
        }
    }
}

impl MpoLinear {
    pub fn forward_with_tape(
        &self,
        x: &[f32],
        y: &mut [f32],
        batch: usize,
        reg: &mut MpoAdRegion,
    ) {
        if batch == 0 {
            return;
        }
        let d_tot = self.d_tot();
        assert_eq!(x.len(), batch * d_tot);
        assert_eq!(y.len(), batch * d_tot);
        reg.ensure_capacity(self, batch);

        let r3 = self.cores[3].r_in;
        let r2 = self.cores[2].r_in;
        let r1 = self.cores[1].r_in;

        if batch < 4 {
            forward_with_tape_slice(
                self,
                x,
                y,
                &mut reg.h3[..batch * d_tot * r3],
                &mut reg.h2[..batch * d_tot * r2],
                &mut reg.h1[..batch * d_tot * r1],
                batch,
                &mut reg.work_a,
            );
            return;
        }

        let chunks = 16usize.min(batch);
        let max_r = self
            .cores
            .iter()
            .map(|c| c.r_in.max(c.r_out))
            .max()
            .unwrap_or(1);
        let max_b = batch.div_ceil(chunks);
        let work_stride = max_b * d_tot * max_r;

        struct FwdTapeCtx<'a> {
            mpo: &'a MpoLinear,
            x: *const f32,
            y: *mut f32,
            h3: *mut f32,
            h2: *mut f32,
            h1: *mut f32,
            work_a: *mut f32,
            work_stride: usize,
            d_tot: usize,
            r3: usize,
            r2: usize,
            r1: usize,
            batch: usize,
            chunks: usize,
        }
        extern "C" fn fwd_tape_worker(raw: *mut c_void, idx: usize) {
            unsafe {
                let c = &*(raw as *const FwdTapeCtx<'_>);
                let b0 = (idx * c.batch) / c.chunks;
                let b1 = ((idx + 1) * c.batch) / c.chunks;
                let blen = b1 - b0;
                if blen == 0 {
                    return;
                }
                let xs = std::slice::from_raw_parts(c.x.add(b0 * c.d_tot), blen * c.d_tot);
                let ys = std::slice::from_raw_parts_mut(c.y.add(b0 * c.d_tot), blen * c.d_tot);
                let h3s = std::slice::from_raw_parts_mut(
                    c.h3.add(b0 * c.d_tot * c.r3),
                    blen * c.d_tot * c.r3,
                );
                let h2s = std::slice::from_raw_parts_mut(
                    c.h2.add(b0 * c.d_tot * c.r2),
                    blen * c.d_tot * c.r2,
                );
                let h1s = std::slice::from_raw_parts_mut(
                    c.h1.add(b0 * c.d_tot * c.r1),
                    blen * c.d_tot * c.r1,
                );
                let wa = std::slice::from_raw_parts_mut(
                    c.work_a.add(idx * c.work_stride),
                    c.work_stride,
                );
                forward_with_tape_slice(c.mpo, xs, ys, h3s, h2s, h1s, blen, wa);
            }
        }

        let mut ctx = FwdTapeCtx {
            mpo: self,
            x: x.as_ptr(),
            y: y.as_mut_ptr(),
            h3: reg.h3.as_mut_ptr(),
            h2: reg.h2.as_mut_ptr(),
            h1: reg.h1.as_mut_ptr(),
            work_a: reg.work_a.as_mut_ptr(),
            work_stride,
            d_tot,
            r3,
            r2,
            r1,
            batch,
            chunks,
        };
        unsafe {
            ffi::phase_par_for(chunks, (&mut ctx as *mut FwdTapeCtx<'_>).cast(), fwd_tape_worker)
        };
    }

    pub fn backward(
        &self,
        x: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        dw_rtl: &mut [Vec<f32>; 4],
        batch: usize,
        reg: &mut MpoAdRegion,
    ) {
        if batch == 0 {
            for k in 0..4 {
                dw_rtl[k].resize(self.cores[k].w_rtl.len(), 0.0);
                dw_rtl[k].fill(0.0);
            }
            return;
        }
        let d_tot = self.d_tot();
        assert_eq!(x.len(), batch * d_tot);
        assert_eq!(dy.len(), batch * d_tot);
        assert_eq!(dx.len(), batch * d_tot);
        reg.ensure_capacity(self, batch);

        let params = self.total_params();
        let r3 = self.cores[3].r_in;
        let r2 = self.cores[2].r_in;
        let r1 = self.cores[1].r_in;

        if batch < 4 {
            let dw_buf = &mut reg.dw_partials[..params];
            backward_slice(
                self,
                x,
                dy,
                &reg.h3[..batch * d_tot * r3],
                &reg.h2[..batch * d_tot * r2],
                &reg.h1[..batch * d_tot * r1],
                dx,
                dw_buf,
                batch,
                &mut reg.work_a,
                &mut reg.work_b,
            );
            let mut off = 0usize;
            for k in 0..4 {
                let len = self.cores[k].w_rtl.len();
                dw_rtl[k].resize(len, 0.0);
                dw_rtl[k].copy_from_slice(&dw_buf[off..off + len]);
                off += len;
            }
            return;
        }

        let chunks = 16usize.min(batch);
        let max_r = self
            .cores
            .iter()
            .map(|c| c.r_in.max(c.r_out))
            .max()
            .unwrap_or(1);
        let max_b = batch.div_ceil(chunks);
        let work_stride = max_b * d_tot * max_r;

        struct BwdCtx<'a> {
            mpo: &'a MpoLinear,
            x: *const f32,
            dy: *const f32,
            h3: *const f32,
            h2: *const f32,
            h1: *const f32,
            dx: *mut f32,
            dw_partials: *mut f32,
            work_a: *mut f32,
            work_b: *mut f32,
            work_stride: usize,
            params: usize,
            d_tot: usize,
            r3: usize,
            r2: usize,
            r1: usize,
            batch: usize,
            chunks: usize,
        }
        extern "C" fn bwd_worker(raw: *mut c_void, idx: usize) {
            unsafe {
                let c = &*(raw as *const BwdCtx<'_>);
                let b0 = (idx * c.batch) / c.chunks;
                let b1 = ((idx + 1) * c.batch) / c.chunks;
                let blen = b1 - b0;
                let dw_part =
                    std::slice::from_raw_parts_mut(c.dw_partials.add(idx * c.params), c.params);
                if blen == 0 {
                    dw_part.fill(0.0);
                    return;
                }
                let xs = std::slice::from_raw_parts(c.x.add(b0 * c.d_tot), blen * c.d_tot);
                let dys = std::slice::from_raw_parts(c.dy.add(b0 * c.d_tot), blen * c.d_tot);
                let h3s = std::slice::from_raw_parts(
                    c.h3.add(b0 * c.d_tot * c.r3),
                    blen * c.d_tot * c.r3,
                );
                let h2s = std::slice::from_raw_parts(
                    c.h2.add(b0 * c.d_tot * c.r2),
                    blen * c.d_tot * c.r2,
                );
                let h1s = std::slice::from_raw_parts(
                    c.h1.add(b0 * c.d_tot * c.r1),
                    blen * c.d_tot * c.r1,
                );
                let dxs = std::slice::from_raw_parts_mut(c.dx.add(b0 * c.d_tot), blen * c.d_tot);
                let wa = std::slice::from_raw_parts_mut(
                    c.work_a.add(idx * c.work_stride),
                    c.work_stride,
                );
                let wb = std::slice::from_raw_parts_mut(
                    c.work_b.add(idx * c.work_stride),
                    c.work_stride,
                );
                backward_slice(c.mpo, xs, dys, h3s, h2s, h1s, dxs, dw_part, blen, wa, wb);
            }
        }

        let mut ctx = BwdCtx {
            mpo: self,
            x: x.as_ptr(),
            dy: dy.as_ptr(),
            h3: reg.h3.as_ptr(),
            h2: reg.h2.as_ptr(),
            h1: reg.h1.as_ptr(),
            dx: dx.as_mut_ptr(),
            dw_partials: reg.dw_partials.as_mut_ptr(),
            work_a: reg.work_a.as_mut_ptr(),
            work_b: reg.work_b.as_mut_ptr(),
            work_stride,
            params,
            d_tot,
            r3,
            r2,
            r1,
            batch,
            chunks,
        };
        unsafe { ffi::phase_par_for(chunks, (&mut ctx as *mut BwdCtx<'_>).cast(), bwd_worker) };

        let mut off = 0usize;
        for k in 0..4 {
            let len = self.cores[k].w_rtl.len();
            dw_rtl[k].resize(len, 0.0);
            dw_rtl[k].fill(0.0);
            for w in 0..chunks {
                let src = &reg.dw_partials[w * params + off..w * params + off + len];
                for i in 0..len {
                    dw_rtl[k][i] += src[i];
                }
            }
            off += len;
        }
    }

    /// Region-allocated backward pass: writes `dx` and `dg[0..4]` directly inside `grad_reg`.
    pub fn backward_in_region<'a>(
        &self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        tape_reg: &mut MpoAdRegion,
        grad_reg: &'a RegionArena,
    ) -> Result<(&'a mut [f32], [&'a mut [f32]; 4]), TensorError> {
        let d_tot = self.d_tot();
        let dx_buf = grad_reg.alloc_zeroed::<f32>(batch * d_tot)?;
        let mut dw_tmp = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        self.backward(x, dy, dx_buf, &mut dw_tmp, batch, tape_reg);

        let dg0 = grad_reg.alloc_zeroed::<f32>(self.cores[0].data.len())?;
        let dg1 = grad_reg.alloc_zeroed::<f32>(self.cores[1].data.len())?;
        let dg2 = grad_reg.alloc_zeroed::<f32>(self.cores[2].data.len())?;
        let dg3 = grad_reg.alloc_zeroed::<f32>(self.cores[3].data.len())?;
        let dgs = [dg0, dg1, dg2, dg3];
        for k in 0..4 {
            let ltr = self.dw_rtl_to_ltr(k, &dw_tmp[k]);
            dgs[k].copy_from_slice(&ltr);
        }
        Ok((dx_buf, dgs))
    }
}

/* =========================================================================
 * MPS VQE Reverse-Mode Adjoint AD (chi_lam >= 3 * chi_psi + N<=26 fallback)
 * ========================================================================= */

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VqeGateKind {
    H = 0,
    X = 1,
    Rx = 2,
    Ry = 3,
    Rz = 4,
    Cnot = 5,
    Cz = 6,
    Rzz = 7,
}

#[derive(Clone, Copy, Debug)]
pub struct VqeGate {
    pub kind: VqeGateKind,
    pub q0: usize,
    pub q1: usize,
    pub param_idx: Option<usize>,
}

impl VqeGate {
    pub fn single(kind: VqeGateKind, q0: usize, param_idx: Option<usize>) -> Self {
        Self {
            kind,
            q0,
            q1: 0,
            param_idx,
        }
    }

    pub fn two_qubit(
        kind: VqeGateKind,
        q0: usize,
        q1: usize,
        param_idx: Option<usize>,
    ) -> Self {
        Self {
            kind,
            q0,
            q1,
            param_idx,
        }
    }
}

#[derive(Clone, Debug)]
pub struct IsingHamiltonian {
    pub n_qubits: usize,
    pub hx: Vec<f64>,
    pub hz: Vec<f64>,
    pub jzz: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct MpsVqeGradResult {
    pub grads: Vec<f64>,
    pub energy: f64,
    pub chi_psi: usize,
    pub chi_lam: usize,
    pub initial_trunc_err: f64,
    pub trunc_err: f64,
    pub fallback_triggered: bool,
    pub warning: Option<String>,
}

/// Computes reverse-mode adjoint VQE gradients `d<psi(theta)|H|psi(theta)>/dtheta`
/// using caller's `RegionArena`, enforcing `chi_lam >= 3 * chi_psi` and triggering
/// auto-fallback warning + recovery if `trunc_err > 1e-4` on `N <= 26`.
pub fn mps_vqe_grad(
    region: &RegionArena,
    n_qubits: usize,
    chi_psi: usize,
    gates: &[VqeGate],
    theta: &[f64],
    ham: &IsingHamiltonian,
) -> Result<MpsVqeGradResult, TensorError> {
    if ham.n_qubits != n_qubits {
        return Err(TensorError::new("Hamiltonian n_qubits mismatch"));
    }
    if !ham.hx.is_empty() && ham.hx.len() != n_qubits {
        return Err(TensorError::new("Hamiltonian hx length mismatch"));
    }
    if !ham.hz.is_empty() && ham.hz.len() != n_qubits {
        return Err(TensorError::new("Hamiltonian hz length mismatch"));
    }
    if n_qubits > 1 && !ham.jzz.is_empty() && ham.jzz.len() != n_qubits - 1 {
        return Err(TensorError::new("Hamiltonian jzz length mismatch"));
    }

    let c_gates: Vec<ffi::PhaseVqeGate> = gates
        .iter()
        .map(|g| ffi::PhaseVqeGate {
            kind: g.kind as i32,
            q0: g.q0,
            q1: g.q1,
            param_idx: g.param_idx.map(|p| p as i32).unwrap_or(-1),
        })
        .collect();

    let c_ham = ffi::PhaseIsingHam {
        n_qubits,
        hx: if ham.hx.is_empty() {
            std::ptr::null()
        } else {
            ham.hx.as_ptr()
        },
        hz: if ham.hz.is_empty() {
            std::ptr::null()
        } else {
            ham.hz.as_ptr()
        },
        jzz: if ham.jzz.is_empty() {
            std::ptr::null()
        } else {
            ham.jzz.as_ptr()
        },
    };

    let mut raw_res = ffi::PhaseMpsAdResult {
        grads: std::ptr::null_mut(),
        n_params: 0,
        energy: 0.0,
        chi_psi: 0,
        chi_lam: 0,
        initial_trunc_err: 0.0,
        trunc_err: 0.0,
        fallback_triggered: false,
        warning: [0u8; 256],
    };

    let rc = unsafe {
        ffi::phase_mps_vqe_grad(
            region.raw(),
            n_qubits,
            chi_psi,
            c_gates.as_ptr(),
            c_gates.len(),
            theta.as_ptr(),
            theta.len(),
            &c_ham,
            &mut raw_res,
        )
    };
    if rc != 0 {
        return Err(TensorError::new("phase_mps_vqe_grad failed"));
    }

    let grads = if raw_res.n_params == 0 || raw_res.grads.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(raw_res.grads, raw_res.n_params) }.to_vec()
    };

    let warning = if raw_res.warning[0] != 0 {
        let cstr = unsafe { CStr::from_ptr(raw_res.warning.as_ptr().cast()) };
        Some(cstr.to_string_lossy().into_owned())
    } else {
        None
    };

    Ok(MpsVqeGradResult {
        grads,
        energy: raw_res.energy,
        chi_psi: raw_res.chi_psi,
        chi_lam: raw_res.chi_lam,
        initial_trunc_err: raw_res.initial_trunc_err,
        trunc_err: raw_res.trunc_err,
        fallback_triggered: raw_res.fallback_triggered,
        warning,
    })
}
