use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

fn alloc_128_f32(len: usize) -> (*mut f32, Layout) {
    let layout = Layout::from_size_align(len * 4, 128).unwrap();
    let ptr = unsafe { alloc_zeroed(layout) as *mut f32 };
    (ptr, layout)
}

fn gemm_tile_range(
    a: &[f32],
    b: &[f32],
    bias: &[f32],
    c: &mut [f32],
    m_start: usize,
    m_end: usize,
    n: usize,
    k: usize,
) {
    const TILE: usize = 64;
    c[m_start * n..m_end * n].fill(0.0);
    for i0 in (m_start..m_end).step_by(TILE) {
        let i_max = (i0 + TILE).min(m_end);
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
    for i in m_start..m_end {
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
    let workers: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .filter(|&w| w > 0)
        .unwrap_or(10);
    const WARMUP: usize = 3;
    const ITERS: usize = 25;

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

    // Persistent worker pool across all WARMUP + ITERS
    let total_runs = WARMUP + ITERS;
    let b_start = Arc::new(Barrier::new(workers + 1));
    let b_end = Arc::new(Barrier::new(workers + 1));
    let a_addr = ap as usize;
    let b_addr = bp as usize;
    let bias_addr = biasp as usize;
    let c_addr = cp as usize;

    let mut handles = Vec::with_capacity(workers);
    for tid in 0..workers {
        let bs = Arc::clone(&b_start);
        let be = Arc::clone(&b_end);
        let m_start = (M * tid) / workers;
        let m_end = (M * (tid + 1)) / workers;
        handles.push(thread::spawn(move || {
            let a_s = unsafe { std::slice::from_raw_parts(a_addr as *const f32, M * K) };
            let b_s = unsafe { std::slice::from_raw_parts(b_addr as *const f32, K * N) };
            let bias_s = unsafe { std::slice::from_raw_parts(bias_addr as *const f32, N) };
            let c_ptr = c_addr as *mut f32;
            let row_slice = unsafe {
                std::slice::from_raw_parts_mut(c_ptr.add(m_start * N), (m_end - m_start) * N)
            };
            for _ in 0..total_runs {
                bs.wait();
                gemm_tile_range(
                    a_s,
                    b_s,
                    bias_s,
                    unsafe { std::slice::from_raw_parts_mut(c_ptr, M * N) },
                    m_start,
                    m_end,
                    N,
                    K,
                );
                let _ = row_slice;
                be.wait();
            }
        }));
    }

    for _ in 0..WARMUP {
        b_start.wait();
        b_end.wait();
    }
    let t0 = Instant::now();
    for _ in 0..ITERS {
        b_start.wait();
        b_end.wait();
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / (ITERS as f64);

    for h in handles {
        h.join().unwrap();
    }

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
