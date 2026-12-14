use std::thread;
use std::time::Instant;

fn step_spawn(
    row_ptr: &[usize],
    col_idx: &[usize],
    out_deg: &[f64],
    rank: &mut [f64],
    damping: f64,
) -> f64 {
    let n = rank.len();
    let mut next = vec![0.0f64; n];
    let threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(15);
    let chunk = ((n + threads - 1) / threads).max(1);
    let base = (1.0 - damping) / (n as f64);

    thread::scope(|s| {
        for (tid, next_chunk) in next.chunks_mut(chunk).enumerate() {
            let u0 = tid * chunk;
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
            .chunks_mut(chunk)
            .zip(next.chunks(chunk))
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

fn main() {
    const N: usize = 3_000_000;
    const M: usize = 31_000_000;

    let mut row_ptr = vec![0usize; N + 1];
    let mut col_idx = vec![0usize; M];
    let mut out_deg = vec![0.0f64; N];
    let mut rank = vec![1.0f64 / (N as f64); N];

    let mut acc_e = 0usize;
    for u in 0..N {
        row_ptr[u] = acc_e;
        let deg: usize = if u % 3 == 0 { 11 } else { 10 };
        for k in 0..deg {
            let v = (u.wrapping_mul(2654435761)
                .wrapping_add(k.wrapping_mul(40503))
                .wrapping_add(17))
                % N;
            col_idx[acc_e + k] = v;
        }
        acc_e += deg;
    }
    row_ptr[N] = acc_e;
    for &v in &col_idx {
        out_deg[v] += 1.0;
    }
    for d in &mut out_deg {
        if *d < 1.0 {
            *d = 1.0;
        }
    }

    let damping = 0.85f64;
    step_spawn(&row_ptr, &col_idx, &out_deg, &mut rank, damping);
    step_spawn(&row_ptr, &col_idx, &out_deg, &mut rank, damping);

    let mut last_diff = 0.0;
    let t0 = Instant::now();
    for _ in 0..6 {
        last_diff = step_spawn(&row_ptr, &col_idx, &out_deg, &mut rank, damping);
    }
    let per_iter_ms = t0.elapsed().as_secs_f64() * 1000.0 / 6.0;

    let mut chk = 0.0f64;
    for u in (0..N).step_by(1021) {
        chk += rank[u];
    }
    println!("{per_iter_ms:.6}");
    println!("{last_diff:.12}");
    println!("{chk:.12}");
}
