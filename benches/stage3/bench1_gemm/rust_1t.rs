use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::time::Instant;

fn alloc_128_f32(len: usize) -> (*mut f32, Layout) {
    let layout = Layout::from_size_align(len * 4, 128).unwrap();
    let ptr = unsafe { alloc_zeroed(layout) as *mut f32 };
    (ptr, layout)
}

fn gemm_bias_relu_1t(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    const TILE: usize = 64;
    c.fill(0.0);
    for i0 in (0..m).step_by(TILE) {
        let i_max = (i0 + TILE).min(m);
        for p0 in (0..k).step_by(TILE) {
            let p_max = (p0 + TILE).min(k);
            for j0 in (0..n).step_by(TILE) {
                let j_max = (j0 + TILE).min(n);
                for i in i0..i_max {
                    let c_row = &mut c[i * n..(i + 1) * n];
                    for p in p0..p_max {
                        let a_ip = a[i * k + p];
                        let b_row = &b[p * n + j0..p * n + j_max];
                        for (c_ij, &b_pj) in c_row[j0..j_max].iter_mut().zip(b_row) {
                            *c_ij += a_ip * b_pj;
                        }
                    }
                }
            }
        }
    }
    for i in 0..m {
        let row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let v = row[j] + bias[j];
            row[j] = if v > 0.0 { v } else { 0.0 };
        }
    }
}

fn main() {
    const M: usize = 1024;
    const N: usize = 1024;
    const K: usize = 1024;
    const WARMUP: usize = 2;
    const ITERS: usize = 5;

    let (ap, al) = alloc_128_f32(M * K);
    let (bp, bl) = alloc_128_f32(K * N);
    let (biasp, biasl) = alloc_128_f32(N);
    let (cp, cl) = alloc_128_f32(M * N);

    let a = unsafe { std::slice::from_raw_parts_mut(ap, M * K) };
    let b = unsafe { std::slice::from_raw_parts_mut(bp, K * N) };
    let bias = unsafe { std::slice::from_raw_parts_mut(biasp, N) };
    let c = unsafe { std::slice::from_raw_parts_mut(cp, M * N) };

    for i in 0..(M * K) {
        a[i] = ((i % 17) as f32) * 0.03125 - 0.25;
    }
    for i in 0..(K * N) {
        b[i] = ((i % 13) as f32) * 0.03125 - 0.1875;
    }
    for j in 0..N {
        bias[j] = ((j % 9) as f32) * 0.125 - 0.5;
    }

    for _ in 0..WARMUP {
        gemm_bias_relu_1t(a, b, bias, c, M, N, K);
    }
    let t0 = Instant::now();
    for _ in 0..ITERS {
        gemm_bias_relu_1t(a, b, bias, c, M, N, K);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / (ITERS as f64);

    let mut chk = 0.0f64;
    for idx in (0..(M * N)).step_by(997) {
        chk += c[idx] as f64;
    }
    println!("{elapsed_ms:.6}");
    println!("{chk:.6}");

    unsafe {
        dealloc(ap as *mut u8, al);
        dealloc(bp as *mut u8, bl);
        dealloc(biasp as *mut u8, biasl);
        dealloc(cp as *mut u8, cl);
    }
}
