use std::thread;

pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    const TILE: usize = 64;
    let threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(4).min(m);
    let rows_per_t = (m + threads - 1) / threads;
    thread::scope(|s| {
        for (tid, c_chunk) in c.chunks_mut(rows_per_t * n).enumerate() {
            let row0 = tid * rows_per_t;
            let row1 = (row0 + c_chunk.len() / n).min(m);
            s.spawn(move || {
                c_chunk.fill(0.0);
                for i0 in (row0..row1).step_by(TILE) {
                    let i_max = (i0 + TILE).min(row1);
                    for p0 in (0..k).step_by(TILE) {
                        let p_max = (p0 + TILE).min(k);
                        for j0 in (0..n).step_by(TILE) {
                            let j_max = (j0 + TILE).min(n);
                            for i in i0..i_max {
                                let c_row = &mut c_chunk[(i - row0) * n..(i - row0 + 1) * n];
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
            });
        }
    });
}
