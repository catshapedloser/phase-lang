use crate::ffi;
use std::ffi::c_void;

#[derive(Clone, Debug)]
pub struct MpoCore {
    pub r_in: usize,
    pub out_d: usize,
    pub in_d: usize,
    pub r_out: usize,
    pub data: Vec<f32>,  // [r_in][in_d][out_d][r_out] (LTR)
    pub w_rtl: Vec<f32>, // [in_d * r_out][out_d * r_in] (Zero-Pack RTL GEMM)
}

#[derive(Clone, Debug)]
pub struct MpoLinear {
    pub dims: [usize; 4],
    pub cores: Vec<MpoCore>,
}

impl MpoLinear {
    pub fn new(dims: [usize; 4], chi: usize, seed: u64) -> Self {
        Self::new_with_ranks(dims, [1, chi, chi, chi, 1], seed)
    }

    pub fn new_with_ranks(dims: [usize; 4], ranks: [usize; 5], seed: u64) -> Self {
        assert_eq!(ranks[0], 1, "MPO ranks[0] must be 1");
        assert_eq!(ranks[4], 1, "MPO ranks[4] must be 1");
        let mut s = seed;
        let mut next_f32 = || {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.25
        };
        let mut cores = Vec::with_capacity(4);
        for k in 0..4 {
            let r_in = ranks[k];
            let r_out = ranks[k + 1];
            let d = dims[k];
            let len = r_in * d * d * r_out;
            let data: Vec<f32> = (0..len).map(|_| next_f32()).collect();
            let mut w_rtl = vec![0.0f32; len];
            for ri in 0..r_in {
                for ik in 0..d {
                    for ok in 0..d {
                        for ro in 0..r_out {
                            let v = data[((ri * d + ik) * d + ok) * r_out + ro];
                            w_rtl[(ik * r_out + ro) * (d * r_in) + (ok * r_in + ri)] = v;
                        }
                    }
                }
            }
            cores.push(MpoCore {
                r_in,
                out_d: d,
                in_d: d,
                r_out,
                data,
                w_rtl,
            });
        }
        Self { dims, cores }
    }

    pub fn from_cores(dims: [usize; 4], ranks: [usize; 5], cores_ltr: [Vec<f32>; 4]) -> Self {
        assert_eq!(ranks[0], 1);
        assert_eq!(ranks[4], 1);
        let mut mpo = Self::new_with_ranks(dims, ranks, 0);
        for (k, data) in cores_ltr.into_iter().enumerate() {
            assert_eq!(data.len(), mpo.cores[k].data.len());
            mpo.cores[k].data = data;
            mpo.sync_core_rtl(k);
        }
        mpo
    }

    pub fn d_tot(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn total_params(&self) -> usize {
        self.cores.iter().map(|c| c.data.len()).sum()
    }

    pub fn sync_core_rtl(&mut self, k: usize) {
        let c = &mut self.cores[k];
        let d = c.in_d;
        let r_in = c.r_in;
        let r_out = c.r_out;
        for ri in 0..r_in {
            for ik in 0..d {
                for ok in 0..d {
                    for ro in 0..r_out {
                        let v = c.data[((ri * d + ik) * d + ok) * r_out + ro];
                        c.w_rtl[(ik * r_out + ro) * (d * r_in) + (ok * r_in + ri)] = v;
                    }
                }
            }
        }
    }

    pub fn dw_rtl_to_ltr(&self, k: usize, dw_rtl: &[f32]) -> Vec<f32> {
        let c = &self.cores[k];
        let d = c.in_d;
        let r_in = c.r_in;
        let r_out = c.r_out;
        let mut dg = vec![0.0f32; c.data.len()];
        for ri in 0..r_in {
            for ik in 0..d {
                for ok in 0..d {
                    for ro in 0..r_out {
                        dg[((ri * d + ik) * d + ok) * r_out + ro] =
                            dw_rtl[(ik * r_out + ro) * (d * r_in) + (ok * r_in + ri)];
                    }
                }
            }
        }
        dg
    }

    /// Reference exact scalar MPO forward (LTR).
    pub fn forward(
        &self,
        x: &[f32],
        y: &mut [f32],
        batch: usize,
        buf_a: &mut Vec<f32>,
        buf_b: &mut Vec<f32>,
    ) {
        if batch == 0 {
            return;
        }
        let d_tot = self.d_tot();
        assert_eq!(x.len(), batch * d_tot);
        assert_eq!(y.len(), batch * d_tot);

        let mut cur_left = 1usize;
        let mut cur_right = d_tot;

        for (k, core) in self.cores.iter().enumerate() {
            let in_k = core.in_d;
            let out_k = core.out_d;
            let r_in = core.r_in;
            let r_out = core.r_out;
            let next_right = cur_right / in_k;
            let next_left = cur_left * out_k;

            let out_len = batch * next_left * next_right * r_out;
            let (src, dst): (&[f32], &mut [f32]) = if k == 0 {
                if buf_a.len() < out_len {
                    buf_a.resize(out_len, 0.0);
                }
                (x, &mut buf_a[..out_len])
            } else if k == 3 {
                let s_len = batch * cur_left * cur_right * r_in;
                (&buf_a[..s_len], y)
            } else if k % 2 == 1 {
                if buf_b.len() < out_len {
                    buf_b.resize(out_len, 0.0);
                }
                let s_len = batch * cur_left * cur_right * r_in;
                (&buf_a[..s_len], &mut buf_b[..out_len])
            } else {
                if buf_a.len() < out_len {
                    buf_a.resize(out_len, 0.0);
                }
                let s_len = batch * cur_left * cur_right * r_in;
                (&buf_b[..s_len], &mut buf_a[..out_len])
            };

            dst.fill(0.0);
            let out_ro = out_k * r_out;

            for b in 0..batch {
                let src_b = b * cur_left * cur_right * r_in;
                let dst_b = b * next_left * next_right * r_out;
                for l in 0..cur_left {
                    let src_bl = src_b + l * cur_right * r_in;
                    let dst_bl = dst_b + l * out_k * next_right * r_out;
                    for ik in 0..in_k {
                        for rem in 0..next_right {
                            let src_base = src_bl + (ik * next_right + rem) * r_in;
                            for ri in 0..r_in {
                                let sval = src[src_base + ri];
                                let c_base = (ri * in_k + ik) * out_ro;
                                for ok in 0..out_k {
                                    let dst_row = dst_bl + (ok * next_right + rem) * r_out;
                                    let c_row = c_base + ok * r_out;
                                    for ro in 0..r_out {
                                        dst[dst_row + ro] += sval * core.data[c_row + ro];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cur_left = next_left;
            cur_right = next_right;
        }
    }

    pub(crate) fn forward_rtl_slice_prealloc(
        &self,
        x: &[f32],
        y: &mut [f32],
        batch: usize,
        work_a: &mut [f32],
        work_b: &mut [f32],
    ) {
        let d_tot = self.d_tot();
        let mut out_suffix = 1usize;
        let mut in_rem = d_tot;

        for k in (0..4).rev() {
            let core = &self.cores[k];
            let in_k = core.in_d;
            let out_k = core.out_d;
            let r_in = core.r_in;
            let r_out = core.r_out;
            let in_prefix = in_rem / in_k;

            let m_rows = batch * out_suffix * in_prefix;
            let k_dim = in_k * r_out;
            let n_dim = out_k * r_in;

            let src_ptr = if k == 3 { x.as_ptr() } else { work_b.as_ptr() };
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

            let dst_slice: &mut [f32] = if k == 0 {
                y
            } else {
                &mut work_b[..batch * out_k * out_suffix * in_prefix * r_in]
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
                                dst_slice[dbase..dbase + r_in]
                                    .copy_from_slice(&work_a[s0..s0 + r_in]);
                            }
                        }
                    }
                }
            }

            out_suffix *= out_k;
            in_rem = in_prefix;
        }
    }

    pub fn forward_rtl_slice(
        &self,
        x: &[f32],
        y: &mut [f32],
        batch: usize,
        work_a: &mut Vec<f32>,
        work_b: &mut Vec<f32>,
    ) {
        if batch == 0 {
            return;
        }
        let d_tot = self.d_tot();
        let max_r = self
            .cores
            .iter()
            .map(|c| c.r_in.max(c.r_out))
            .max()
            .unwrap_or(1);
        let need = batch * d_tot * max_r;
        if work_a.len() < need {
            work_a.resize(need, 0.0);
        }
        if work_b.len() < need {
            work_b.resize(need, 0.0);
        }
        self.forward_rtl_slice_prealloc(x, y, batch, work_a, work_b);
    }

    /// Zero-Pack Cyclic-Roll RTL GEMM-MPO using Phase's FP32 SME2 + GCD parallel dispatch.
    pub fn forward_fast(
        &self,
        x: &[f32],
        y: &mut [f32],
        batch: usize,
        work_a: &mut Vec<f32>,
        work_b: &mut Vec<f32>,
    ) {
        self.forward_fast_chunks(x, y, batch, 16, work_a, work_b);
    }

    pub fn forward_fast_chunks(
        &self,
        x: &[f32],
        y: &mut [f32],
        batch: usize,
        max_chunks: usize,
        work_a: &mut Vec<f32>,
        work_b: &mut Vec<f32>,
    ) {
        if batch == 0 {
            return;
        }
        let d_tot = self.d_tot();
        assert_eq!(x.len(), batch * d_tot);
        assert_eq!(y.len(), batch * d_tot);

        if batch < 4 || max_chunks <= 1 {
            self.forward_rtl_slice(x, y, batch, work_a, work_b);
            return;
        }

        let chunks = max_chunks.min(16).min(batch);
        let max_r = self
            .cores
            .iter()
            .map(|c| c.r_in.max(c.r_out))
            .max()
            .unwrap_or(1);
        let max_b_per_chunk = batch.div_ceil(chunks);
        let stride = max_b_per_chunk * d_tot * max_r;
        let total_work = chunks * stride;
        if work_a.len() < total_work {
            work_a.resize(total_work, 0.0);
        }
        if work_b.len() < total_work {
            work_b.resize(total_work, 0.0);
        }

        struct MpoGcdCtx<'a> {
            mpo: &'a MpoLinear,
            x: *const f32,
            y: *mut f32,
            work_a: *mut f32,
            work_b: *mut f32,
            stride: usize,
            d_tot: usize,
            batch: usize,
            chunks: usize,
        }
        extern "C" fn mpo_worker(raw: *mut c_void, idx: usize) {
            unsafe {
                let ctx = &*(raw as *const MpoGcdCtx<'_>);
                let b0 = (idx * ctx.batch) / ctx.chunks;
                let b1 = ((idx + 1) * ctx.batch) / ctx.chunks;
                let blen = b1 - b0;
                if blen == 0 {
                    return;
                }
                let xs = std::slice::from_raw_parts(ctx.x.add(b0 * ctx.d_tot), blen * ctx.d_tot);
                let ys =
                    std::slice::from_raw_parts_mut(ctx.y.add(b0 * ctx.d_tot), blen * ctx.d_tot);
                let wa =
                    std::slice::from_raw_parts_mut(ctx.work_a.add(idx * ctx.stride), ctx.stride);
                let wb =
                    std::slice::from_raw_parts_mut(ctx.work_b.add(idx * ctx.stride), ctx.stride);
                ctx.mpo.forward_rtl_slice_prealloc(xs, ys, blen, wa, wb);
            }
        }

        let mut ctx = MpoGcdCtx {
            mpo: self,
            x: x.as_ptr(),
            y: y.as_mut_ptr(),
            work_a: work_a.as_mut_ptr(),
            work_b: work_b.as_mut_ptr(),
            stride,
            d_tot,
            batch,
            chunks,
        };
        unsafe { ffi::phase_par_for(chunks, (&mut ctx as *mut MpoGcdCtx<'_>).cast(), mpo_worker) };
    }

    /// Independent ground-truth 4-mode expansion directly from core tensors `G_0..G_3`.
    pub fn to_dense_matrix(&self) -> Vec<f32> {
        let [d0, d1, d2, d3] = self.dims;
        let d: usize = d0 * d1 * d2 * d3;
        let mut w = vec![0.0f32; d * d];
        let c0 = &self.cores[0];
        let c1 = &self.cores[1];
        let c2 = &self.cores[2];
        let c3 = &self.cores[3];
        let r1_max = c0.r_out;
        let r2_max = c1.r_out;
        let r3_max = c2.r_out;

        for i0 in 0..d0 {
            for o0 in 0..d0 {
                for i1 in 0..d1 {
                    for o1 in 0..d1 {
                        let mut t1 = vec![0.0f32; r2_max];
                        for r1 in 0..r1_max {
                            let g0 = c0.data[(i0 * d0 + o0) * r1_max + r1];
                            let base1 = ((r1 * d1 + i1) * d1 + o1) * r2_max;
                            for r2 in 0..r2_max {
                                t1[r2] += g0 * c1.data[base1 + r2];
                            }
                        }
                        for i2 in 0..d2 {
                            for o2 in 0..d2 {
                                let mut t2 = vec![0.0f32; r3_max];
                                for r2 in 0..r2_max {
                                    let v = t1[r2];
                                    let base2 = ((r2 * d2 + i2) * d2 + o2) * r3_max;
                                    for r3 in 0..r3_max {
                                        t2[r3] += v * c2.data[base2 + r3];
                                    }
                                }
                                for i3 in 0..d3 {
                                    let row = ((i0 * d1 + i1) * d2 + i2) * d3 + i3;
                                    for o3 in 0..d3 {
                                        let col = ((o0 * d1 + o1) * d2 + o2) * d3 + o3;
                                        let mut acc = 0.0f32;
                                        for r3 in 0..r3_max {
                                            let g3 = c3.data[(r3 * d3 + i3) * d3 + o3];
                                            acc += t2[r3] * g3;
                                        }
                                        w[row * d + col] = acc;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        w
    }
}
