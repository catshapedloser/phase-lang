use std::thread;

pub fn pagerank_step(
    row_ptr: &[usize],
    col_idx: &[usize],
    out_deg: &[f64],
    rank: &mut [f64],
    damping: f64,
) -> f64 {
    let n = rank.len();
    assert_eq!(row_ptr.len(), n + 1);
    assert_eq!(out_deg.len(), n);
    let mut next = vec![0.0f64; n];
    let threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(4);
    let chunk = (n + threads - 1).max(1) / threads;
    let base = (1.0 - damping) / (n as f64);

    thread::scope(|s| {
        for (tid, next_chunk) in next.chunks_mut(chunk.max(1)).enumerate() {
            let u0 = tid * chunk.max(1);
            let rank_ref: &[f64] = rank;
            s.spawn(move || {
                for (off, dst) in next_chunk.iter_mut().enumerate() {
                    let u = u0 + off;
                    let mut sum = 0.0;
                    for &v in &col_idx[row_ptr[u]..row_ptr[u + 1]] {
                        sum += rank_ref[v] / out_deg[v];
                    }
                    *dst = base + damping * sum;
                }
            });
        }
    });

    thread::scope(|s| {
        let handles: Vec<_> = rank
            .chunks_mut(chunk.max(1))
            .zip(next.chunks(chunk.max(1)))
            .map(|(rc, nc)| {
                s.spawn(move || {
                    let mut diff = 0.0;
                    for (r, &nx) in rc.iter_mut().zip(nc.iter()) {
                        diff += (nx - *r).abs();
                        *r = nx;
                    }
                    diff
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    })
}
