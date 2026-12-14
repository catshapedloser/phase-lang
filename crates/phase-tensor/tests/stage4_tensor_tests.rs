use phase_tensor::mps::{
    gate_cnot, gate_h, gate_rx, gate_ry, gate_rz, gate_x, gate_z,
};
use phase_tensor::{
    C64, ContractionObjective, IsingHamiltonian, MpoAdRegion, MpoLinear, Mps, RegionArena, Tensor,
    VqeGate, VqeGateKind, complex_qr, complex_svd, einsum_f32, einsum_f64, mps_vqe_grad,
    plan_contraction,
};

fn fill_det_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.5
        })
        .collect()
}

fn apply_dense_1q(st: &mut [C64], q: usize, u: [[C64; 2]; 2]) {
    let step = 1 << q;
    let stride = step << 1;
    let mut base = 0;
    while base < st.len() {
        for off in 0..step {
            let a0 = st[base + off];
            let a1 = st[base + off + step];
            st[base + off] = u[0][0].mul(a0).add(u[0][1].mul(a1));
            st[base + off + step] = u[1][0].mul(a0).add(u[1][1].mul(a1));
        }
        base += stride;
    }
}

fn apply_dense_cnot(st: &mut [C64], ctrl: usize, targ: usize) {
    let cm = 1 << ctrl;
    let tm = 1 << targ;
    for i in 0..st.len() {
        if (i & cm) != 0 && (i & tm) == 0 {
            st.swap(i, i | tm);
        }
    }
}

#[test]
fn test_complex_qr_and_svd_extreme_scales() {
    for &(m, n) in &[(7usize, 4usize), (4, 7), (1, 5), (5, 1), (16, 8)] {
        for &scale in &[1.0f64, 1e150, 1e-150, 1e-316] {
            let mat: Vec<C64> = (0..m * n)
                .map(|i| {
                    C64::new(
                        (((i * 7 + 1) % 13) as f64 * 0.2 - 1.0) * scale,
                        (((i * 5 + 3) % 11) as f64 * 0.2 - 1.0) * scale,
                    )
                })
                .collect();
            let r = m.min(n);

            let (q, r_mat) = complex_qr(&mat, m, n).expect("qr");
            let mut max_qr_err = 0.0f64;
            for i in 0..m {
                for j in 0..n {
                    let mut acc = C64::ZERO;
                    for k in 0..r {
                        acc = acc.add(q[i * r + k].mul(r_mat[k * n + j]));
                    }
                    max_qr_err = max_qr_err.max(mat[i * n + j].sub(acc).abs());
                }
            }
            let qr_tol = if scale < 1e-308 { 1e-6 } else { 1e-12 };
            assert!(max_qr_err / scale < qr_tol);

            let (u, s, vt) = complex_svd(&mat, m, n).expect("svd");
            let mut max_svd_err = 0.0f64;
            for i in 0..m {
                for j in 0..n {
                    let mut acc = C64::ZERO;
                    for k in 0..r {
                        acc = acc.add(u[i * r + k].scale(s[k]).mul(vt[k * n + j]));
                    }
                    max_svd_err = max_svd_err.max(mat[i * n + j].sub(acc).abs());
                }
            }
            let svd_tol = if scale < 1e-308 { 1e-6 } else { 1e-11 };
            assert!(max_svd_err / scale < svd_tol);
        }
    }
    let zero = vec![C64::ZERO; 12];
    let (_, s, _) = complex_svd(&zero, 3, 4).expect("zero svd");
    assert!(s.iter().all(|&v| v == 0.0));

    // Rank-deficient 4x3 rank-1 SVD must return strictly unitary U (U^H U == I_3)
    let u_vec = [
        C64::new(0.5, 0.2),
        C64::new(-1.0, 0.4),
        C64::new(0.3, -0.7),
        C64::new(0.8, 0.1),
    ];
    let v_vec = [
        C64::new(1.0, -0.5),
        C64::new(-2.0, 1.0),
        C64::new(0.5, 1.5),
    ];
    let mut rd = vec![C64::ZERO; 12];
    for i in 0..4 {
        for j in 0..3 {
            rd[i * 3 + j] = u_vec[i].mul(v_vec[j]);
        }
    }
    let (u_rd, s_rd, _) = complex_svd(&rd, 4, 3).expect("rank-deficient svd");
    assert!(s_rd[0] > 1.0 && s_rd[1] < 1e-12 && s_rd[2] < 1e-12);
    for a in 0..3 {
        for b in 0..3 {
            let mut dot = C64::ZERO;
            for i in 0..4 {
                dot = dot.add(u_rd[i * 3 + a].conj().mul(u_rd[i * 3 + b]));
            }
            let tgt = if a == b { C64::ONE } else { C64::ZERO };
            assert!(dot.sub(tgt).abs() < 1e-12, "U not unitary at ({a},{b})");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum NonZeroDisc {
    One = 1,
    _Two = 2,
}

impl Default for NonZeroDisc {
    fn default() -> Self {
        Self::One
    }
}

#[test]
fn test_region_zeroable_and_compute_strides_overflow() {
    let arena = RegionArena::enter().unwrap();
    let zs = arena.alloc_zeroed::<f64>(4).unwrap();
    assert_eq!(zs, &[0.0, 0.0, 0.0, 0.0]);
    let c_zs = arena.alloc_zeroed::<C64>(2).unwrap();
    assert_eq!(c_zs, &[C64::ZERO, C64::ZERO]);

    let enums = arena.alloc_default::<NonZeroDisc>(3).unwrap();
    assert_eq!(enums, &[NonZeroDisc::One, NonZeroDisc::One, NonZeroDisc::One]);
    let bools = arena.alloc_default::<bool>(3).unwrap();
    assert_eq!(bools, &[false, false, false]);

    // compute_strides must reject stride overflow even when dims contains 0!
    let err = Tensor::<f32>::zeros(&[0, usize::MAX / 2, 4]);
    assert!(
        err.is_err(),
        "expected stride overflow error when 0 coexists with huge dims"
    );
}

#[test]
fn test_mps_16q_14layer_chi32_and_norm_scaled_eps() {
    let n = 16usize;
    let mut mps = Mps::zeros(n, 32).unwrap();
    let cnot = gate_cnot();
    for layer in 0..14 {
        for q in 0..n {
            mps.apply_1q(q, gate_ry(0.37 * ((q + 1) as f64) + 0.19 * (layer as f64)))
                .unwrap();
            mps.apply_1q(q, gate_rz(-0.29 * ((q % 5 + 1) as f64))).unwrap();
        }
        let mut q = layer % 2;
        while q + 1 < n {
            mps.apply_2q_svd(q, &cnot, 32, 1e-12).unwrap();
            q += 2;
        }
    }
    assert!(mps.max_bond_dim() <= 32);
    assert!((mps.exp_zz(0, 0).unwrap() - 1.0).abs() < 1e-12);
    let dense = mps.to_dense().unwrap();
    let norm2: f64 = dense.iter().map(|c| c.norm2()).sum();
    assert!((norm2 - 1.0).abs() < 1e-10, "16Q 14L chi=32 norm2={norm2}");
}

#[test]
fn test_mps_exact_10q_and_12q_dense_parity() {
    for &n in &[10usize, 12usize] {
        let mut mps = Mps::zeros(n, 64).expect("mps");
        let mut dense = vec![C64::ZERO; 1 << n];
        dense[0] = C64::ONE;
        let cnot = gate_cnot();

        mps.apply_1q(0, gate_h()).unwrap();
        apply_dense_1q(&mut dense, 0, gate_h());
        for q in 0..(n - 1) {
            mps.apply_2q_svd(q, &cnot, 64, 1e-14).unwrap();
            apply_dense_cnot(&mut dense, q, q + 1);
        }
        for layer in 0..2 {
            for q in 0..n {
                let thy = 0.31 * (q as f64 + 1.0) + 0.7 * (layer as f64);
                let thz = -0.23 * (q as f64) + 0.41 * (layer as f64);
                mps.apply_1q(q, gate_rx(0.11 * (q as f64 + 1.0))).unwrap();
                mps.apply_1q(q, gate_ry(thy)).unwrap();
                mps.apply_1q(q, gate_rz(thz)).unwrap();
                apply_dense_1q(&mut dense, q, gate_rx(0.11 * (q as f64 + 1.0)));
                apply_dense_1q(&mut dense, q, gate_ry(thy));
                apply_dense_1q(&mut dense, q, gate_rz(thz));
            }
            let mut q = layer % 2;
            while q + 1 < n {
                mps.apply_2q_svd(q, &cnot, 64, 1e-14).unwrap();
                apply_dense_cnot(&mut dense, q, q + 1);
                q += 2;
            }
        }

        let mps_dense = mps.to_dense().unwrap();
        let max_err = dense
            .iter()
            .zip(mps_dense.iter())
            .fold(0.0f64, |acc, (&a, &b)| acc.max(a.sub(b).abs()));
        assert!(
            max_err < 1e-12,
            "N={n} MPS vs dense mismatch: {max_err:.3e}"
        );

        let zz_mps = mps.exp_zz(0, n - 1).unwrap();
        let zz_dense: f64 = dense
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let b0 = i & 1;
                let b1 = (i >> (n - 1)) & 1;
                (if b0 == b1 { 1.0 } else { -1.0 }) * a.norm2()
            })
            .sum();
        assert!((zz_mps - zz_dense).abs() < 1e-12);
        assert!((mps.exp_zz(2, 2).unwrap() - 1.0).abs() < 1e-12);

        let z0_mps = mps.expectation_local(0, gate_z()).unwrap();
        let z0_dense: f64 = dense
            .iter()
            .enumerate()
            .map(|(i, a)| (if (i & 1) == 0 { 1.0 } else { -1.0 }) * a.norm2())
            .sum();
        assert!((z0_mps - z0_dense).abs() < 1e-12);
    }
}

#[test]
fn test_mps_from_product_entropy_and_canonical_truncation() {
    let prod_states = [
        [C64::ONE, C64::ZERO],
        [C64::ZERO, C64::ONE],
        [
            C64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            C64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
        ],
    ];
    let prod = Mps::from_product(3, 4, &prod_states).unwrap();
    assert!((prod.bond_entropy(0).unwrap()).abs() < 1e-12);
    assert!((prod.expectation_local(1, gate_z()).unwrap() - (-1.0)).abs() < 1e-12);
    assert!((prod.expectation_local(2, gate_x()).unwrap() - 1.0).abs() < 1e-12);

    // Bell pair entanglement entropy == ln(2)
    let mut bell = Mps::zeros(2, 4).unwrap();
    bell.apply_1q(0, gate_h()).unwrap();
    bell.apply_2q_svd(0, &gate_cnot(), 4, 1e-14).unwrap();
    assert!((bell.bond_entropy(0).unwrap() - 2.0f64.ln()).abs() < 1e-12);

    // Truncation preserves unit norm & high fidelity on 8Q 6-layer brick-wall at chi=4
    let n = 8;
    let mut mps = Mps::zeros(n, 4).unwrap();
    let mut mps_exact = Mps::zeros(n, 64).unwrap();
    let cnot = gate_cnot();
    for layer in 0..6 {
        for q in 0..n {
            let ry = gate_ry(0.55 + 0.23 * q as f64 + 0.17 * layer as f64);
            let rz = gate_rz(-0.37 + 0.19 * q as f64 - 0.11 * layer as f64);
            mps.apply_1q(q, ry).unwrap();
            mps.apply_1q(q, rz).unwrap();
            mps_exact.apply_1q(q, ry).unwrap();
            mps_exact.apply_1q(q, rz).unwrap();
        }
        let mut q = layer % 2;
        while q + 1 < n {
            mps.apply_2q_svd(q, &cnot, 4, 1e-14).unwrap();
            mps_exact.apply_2q_svd(q, &cnot, 64, 1e-14).unwrap();
            q += 2;
        }
    }
    let d_trunc = mps.to_dense().unwrap();
    let d_exact = mps_exact.to_dense().unwrap();
    let norm2: f64 = d_trunc.iter().map(|c| c.norm2()).sum();
    assert!((norm2 - 1.0).abs() < 1e-11);
    let overlap = d_exact
        .iter()
        .zip(d_trunc.iter())
        .fold(C64::ZERO, |acc, (&a, &b)| acc.add(a.conj().mul(b)));
    assert!(overlap.norm2() > 0.99 && mps.truncation_error() > 0.0);
}

#[test]
fn test_mps_64q_ghz_brickwall_and_24_26_memory_reduction() {
    let cnot = gate_cnot();

    // N=24 (dense = 256 MiB) and N=26 (dense = 1 GiB) vs mps[N; chi=16] (< 1 MiB)
    for &n in &[24usize, 26usize] {
        let mut mps = Mps::zeros(n, 16).unwrap();
        mps.apply_1q(0, gate_h()).unwrap();
        for q in 0..(n - 1) {
            mps.apply_2q_svd(q, &cnot, 16, 1e-14).unwrap();
        }
        let dense_bytes = (1usize << n) * std::mem::size_of::<C64>();
        let mps_bytes = mps.peak_bytes();
        assert!(
            mps_bytes < 1024 * 1024,
            "N={n} MPS should be < 1 MiB, got {mps_bytes} B"
        );
        assert!(
            dense_bytes / mps_bytes >= 5,
            "N={n} expected >= 5x memory cut, got {}x",
            dense_bytes / mps_bytes
        );
        assert!((mps.exp_zz(0, n - 1).unwrap() - 1.0).abs() < 1e-12);
        assert!(mps.truncation_error() < 1e-12);
    }

    // 64Q GHZ + 64Q 3-layer brick-wall
    let n64 = 64;
    let mut ghz64 = Mps::zeros(n64, 16).unwrap();
    ghz64.apply_1q(0, gate_h()).unwrap();
    for q in 0..(n64 - 1) {
        ghz64.apply_2q_svd(q, &cnot, 16, 1e-14).unwrap();
    }
    assert!((ghz64.exp_zz(0, 63).unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(ghz64.max_bond_dim(), 2);

    let mut bw64 = Mps::zeros(n64, 16).unwrap();
    for layer in 0..3 {
        for q in 0..n64 {
            bw64.apply_1q(q, gate_ry(0.27 * ((q % 7) as f64 + 1.0) + 0.15 * layer as f64))
                .unwrap();
            bw64.apply_1q(q, gate_rz(-0.19 * ((q % 5) as f64 + 1.0)))
                .unwrap();
        }
        let mut q = layer % 2;
        while q + 1 < n64 {
            bw64.apply_2q_svd(q, &cnot, 16, 1e-14).unwrap();
            q += 2;
        }
    }
    assert!(bw64.exp_zz(31, 32).unwrap().abs() <= 1.0 + 1e-12);
    assert!(bw64.peak_bytes() < 2 * 1024 * 1024);
}

#[test]
fn test_mps_adjoint_ad_chi_lam_3x_finite_diff_and_fallback() {
    let arena = RegionArena::enter().unwrap();
    let n = 6;
    let ham = IsingHamiltonian {
        n_qubits: n,
        hx: vec![0.3, -0.2, 0.4, -0.1, 0.25, -0.35],
        hz: vec![0.5, 0.1, -0.3, 0.2, -0.4, 0.15],
        jzz: vec![0.8, -0.6, 0.7, -0.5, 0.9],
    };

    let mut gates = vec![VqeGate::single(VqeGateKind::H, 0, None)];
    for q in 0..n {
        gates.push(VqeGate::single(VqeGateKind::Ry, q, Some(q)));
    }
    for q in 0..(n - 1) {
        gates.push(VqeGate::two_qubit(VqeGateKind::Cnot, q, q + 1, None));
    }
    for q in 0..n {
        gates.push(VqeGate::single(VqeGateKind::Rz, q, Some(n + q)));
    }
    gates.push(VqeGate::two_qubit(VqeGateKind::Rzz, 1, 2, Some(2 * n)));
    gates.push(VqeGate::single(VqeGateKind::Rx, 3, Some(2 * n + 1)));

    let mut theta: Vec<f64> = (0..(2 * n + 2)).map(|i| 0.27 + 0.13 * i as f64).collect();
    let res = mps_vqe_grad(&arena, n, 8, &gates, &theta, &ham).unwrap();
    assert!(res.chi_lam >= 3 * res.chi_psi);
    assert!(!res.fallback_triggered);

    let eps = 1e-5;
    let mut max_err = 0.0f64;
    for p in 0..theta.len() {
        let orig = theta[p];
        theta[p] = orig + eps;
        let ep = mps_vqe_grad(&arena, n, 8, &gates, &theta, &ham)
            .unwrap()
            .energy;
        theta[p] = orig - eps;
        let em = mps_vqe_grad(&arena, n, 8, &gates, &theta, &ham)
            .unwrap()
            .energy;
        theta[p] = orig;
        let fd = (ep - em) / (2.0 * eps);
        max_err = max_err.max((res.grads[p] - fd).abs());
    }
    assert!(
        max_err < 1e-4,
        "MPS adjoint AD vs finite-diff mismatch: {max_err:.3e}"
    );

    // Force trunc_err > 1e-4 on N=6 (<= 26) using chi_psi=1 on 3-layer entangling circuit
    let mut ent_gates = Vec::new();
    for layer in 0..3 {
        for q in 0..n {
            ent_gates.push(VqeGate::single(VqeGateKind::Ry, q, Some(q)));
        }
        let mut q = layer % 2;
        while q + 1 < n {
            ent_gates.push(VqeGate::two_qubit(VqeGateKind::Cnot, q, q + 1, None));
            q += 2;
        }
    }
    let fb = mps_vqe_grad(&arena, n, 1, &ent_gates, &theta[..n], &ham).unwrap();
    assert!(fb.fallback_triggered);
    assert!(fb.initial_trunc_err > 1e-4);
    assert!(fb.chi_lam >= 3 * fb.chi_psi);
    assert!(fb.warning.is_some());
}

#[test]
fn test_mpo_linear_zero_pack_rtl_and_ad_finite_diff() {
    let dims = [2usize, 3, 2, 3];
    let d_tot: usize = dims.iter().product();
    let mut reg = MpoAdRegion::new();
    let grad_arena = RegionArena::enter().unwrap();

    // batch == 0 no-op
    let mpo0 = MpoLinear::new(dims, 4, 77);
    let (mut wa, mut wb) = (Vec::new(), Vec::new());
    mpo0.forward_fast(&[], &mut [], 0, &mut wa, &mut wb);
    let mut dw0 = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    mpo0.backward(&[], &[], &mut [], &mut dw0, 0, &mut reg);
    for k in 0..4 {
        assert_eq!(dw0[k].len(), mpo0.cores[k].w_rtl.len());
    }

    // batch=1 and batch=9 (GCD) against independent 4-mode expansion AND central finite differences
    for &batch in &[1usize, 9] {
        let mut mpo = MpoLinear::new_with_ranks(dims, [1, 3, 5, 2, 1], 1234 + batch as u64);
        let w_dense = mpo.to_dense_matrix();
        let mut x = fill_det_f32(batch * d_tot, 5678 + batch as u64);
        let dy = fill_det_f32(batch * d_tot, 91011 + batch as u64);
        let mut y_fast = vec![0.0f32; batch * d_tot];
        let mut y_tape = vec![0.0f32; batch * d_tot];

        mpo.forward_fast(&x, &mut y_fast, batch, &mut wa, &mut wb);
        mpo.forward_with_tape(&x, &mut y_tape, batch, &mut reg);

        let mut y_ref = vec![0.0f32; batch * d_tot];
        for b in 0..batch {
            for j in 0..d_tot {
                let mut acc = 0.0f32;
                for k in 0..d_tot {
                    acc += x[b * d_tot + k] * w_dense[k * d_tot + j];
                }
                y_ref[b * d_tot + j] = acc;
            }
        }
        let max_fwd_err = y_fast
            .iter()
            .zip(y_ref.iter())
            .fold(0.0f32, |a, (&p, &q)| a.max((p - q).abs()));
        assert!(max_fwd_err < 1e-4, "MPO forward err={max_fwd_err:.3e}");

        let (dx, dgs) = mpo
            .backward_in_region(&x, &dy, batch, &mut reg, &grad_arena)
            .unwrap();

        let eval_loss = |m: &MpoLinear, xin: &[f32]| -> f64 {
            let mut yt = vec![0.0f32; batch * d_tot];
            let (mut twa, mut twb) = (Vec::new(), Vec::new());
            m.forward_fast(xin, &mut yt, batch, &mut twa, &mut twb);
            yt.iter()
                .zip(dy.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum()
        };

        let eps = 1e-3f32;
        let mut max_dx_err = 0.0f64;
        for i in 0..x.len() {
            let orig = x[i];
            x[i] = orig + eps;
            let lp = eval_loss(&mpo, &x);
            x[i] = orig - eps;
            let lm = eval_loss(&mpo, &x);
            x[i] = orig;
            let fd = (lp - lm) / (2.0 * eps as f64);
            max_dx_err = max_dx_err.max((dx[i] as f64 - fd).abs());
        }
        assert!(max_dx_err < 1e-4, "MPO dX FD err={max_dx_err:.3e}");

        for k in 0..4 {
            let mut max_dg_err = 0.0f64;
            let len = mpo.cores[k].data.len();
            for idx in 0..len {
                let orig = mpo.cores[k].data[idx];
                mpo.cores[k].data[idx] = orig + eps;
                mpo.sync_core_rtl(k);
                let lp = eval_loss(&mpo, &x);
                mpo.cores[k].data[idx] = orig - eps;
                mpo.sync_core_rtl(k);
                let lm = eval_loss(&mpo, &x);
                mpo.cores[k].data[idx] = orig;
                mpo.sync_core_rtl(k);
                let fd = (lp - lm) / (2.0 * eps as f64);
                max_dg_err = max_dg_err.max((dgs[k][idx] as f64 - fd).abs());
            }
            assert!(max_dg_err < 1e-4, "MPO dG_{k} FD err={max_dg_err:.3e}");
        }
    }

    // 4096 -> 4096 ([8,8,8,8], chi=8) forward + backward compression & finiteness check
    let mpo_4k = MpoLinear::new([8, 8, 8, 8], 8, 999);
    assert!(mpo_4k.total_params() * 100 < 4096 * 4096);
    let x4k = fill_det_f32(4 * 4096, 111);
    let dy4k = fill_det_f32(4 * 4096, 222);
    let mut y4k = vec![0.0f32; 4 * 4096];
    let mut dx4k = vec![0.0f32; 4 * 4096];
    let mut dw4k = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    mpo_4k.forward_with_tape(&x4k, &mut y4k, 4, &mut reg);
    mpo_4k.backward(&x4k, &dy4k, &mut dx4k, &mut dw4k, 4, &mut reg);
    assert!(y4k.iter().all(|v| v.is_finite()));
    assert!(dx4k.iter().all(|v| v.is_finite()));
    for dw in &dw4k {
        assert!(dw.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_contraction_planner_and_einsum_execution() {
    // 1. Optimal DP plan on matrix chain A[10, 100] * B[100, 5] * C[5, 50]
    let specs: [(&[usize], &[usize]); 3] = [
        (&[0, 1], &[10, 100]),
        (&[1, 2], &[100, 5]),
        (&[2, 3], &[5, 50]),
    ];
    let plan = plan_contraction(&specs, &[0, 3], ContractionObjective::MinFlops).unwrap();
    assert_eq!(plan.steps.len(), 2);
    assert_eq!(plan.total_flops, 15_000);
    assert_eq!(plan.output_dims, vec![10, 50]);

    // 2. Execute einsum_f32 on 4-tensor network vs naive loop
    let a = Tensor::from_vec(&[3, 4], fill_det_f32(12, 1)).unwrap();
    let b = Tensor::from_vec(&[4, 5], fill_det_f32(20, 2)).unwrap();
    let c = Tensor::from_vec(&[5, 2], fill_det_f32(10, 3)).unwrap();
    let d = Tensor::from_vec(&[2, 6], fill_det_f32(12, 4)).unwrap();

    let out = einsum_f32(
        &[&a, &b, &c, &d],
        &[&[0, 1], &[1, 2], &[2, 3], &[3, 4]],
        &[4, 0],
        ContractionObjective::Balanced,
    )
    .unwrap();
    assert_eq!(out.dims(), &[6, 3]);

    // Ground truth naive loop
    for i4 in 0..6 {
        for i0 in 0..3 {
            let mut acc = 0.0f64;
            for i1 in 0..4 {
                for i2 in 0..5 {
                    for i3 in 0..2 {
                        let va = *a.get(&[i0, i1]).unwrap() as f64;
                        let vb = *b.get(&[i1, i2]).unwrap() as f64;
                        let vc = *c.get(&[i2, i3]).unwrap() as f64;
                        let vd = *d.get(&[i3, i4]).unwrap() as f64;
                        acc += va * vb * vc * vd;
                    }
                }
            }
            let got = *out.get(&[i4, i0]).unwrap() as f64;
            assert!((got - acc).abs() < 1e-4, "einsum mismatch: {got} vs {acc}");
        }
    }

    // 3. Tensor reshape + pairwise f64 contract + trace
    let t1 = Tensor::from_vec(&[2, 3], vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .reshape(&[3, 2])
        .unwrap();
    let t2 = Tensor::from_vec(&[2, 2], vec![1.0f64, 0.0, 0.0, 2.0]).unwrap();
    let t3 = t1.contract(&t2, &[1], &[0]).unwrap();
    assert_eq!(t3.dims(), &[3, 2]);
    assert!((t3.get(&[2, 1]).unwrap() - 12.0).abs() < 1e-12);

    let tr = einsum_f64(&[&t2], &[&[0, 0]], &[], ContractionObjective::MinFlops).unwrap();
    assert!((tr.as_flat()[0] - 3.0).abs() < 1e-12);
}
