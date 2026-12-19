const V: usize = 65536;
const D: usize = 12;
const E: usize = V * D;
const ITERS: usize = 30;

fn build_csr(row_ptr: &mut [usize], col_idx: &mut [usize]) {
    for v in 0..V {
        let base = v * D;
        row_ptr[v] = base;
        for k in 0..D {
            let src = ((v as u64)
                .wrapping_mul(2654435761)
                .wrapping_add((k as u64).wrapping_mul(40503))
                & 65535) as usize;
            col_idx[base + k] = src;
        }
    }
    row_ptr[V] = E;
}

fn pagerank_step(rank: &[f64], next_rank: &mut [f64], row_ptr: &[usize], col_idx: &[usize]) {
    let damp: f64 = 0.85;
    let base: f64 = 0.15 / 65536.0;
    let inv_deg: f64 = 1.0 / 12.0;

    for v in 0..V {
        let start = row_ptr[v];
        let end = row_ptr[v + 1];
        let mut sum: f64 = 0.0;
        for e in start..end {
            let u = col_idx[e];
            sum = sum + rank[u] * inv_deg;
        }
        next_rank[v] = base + damp * sum;
    }
}

fn main() {
    let mut row_ptr = vec![0usize; V + 1];
    let mut col_idx = vec![0usize; E];
    let mut rank = vec![0.0f64; V];
    let mut next_rank = vec![0.0f64; V];

    build_csr(&mut row_ptr, &mut col_idx);

    for v in 0..V {
        let r0 = (1.0 + ((v % 31) as f64) * 0.125) / 65536.0;
        rank[v] = r0;
        next_rank[v] = r0;
    }

    for iter in 0..ITERS {
        if iter % 2 == 0 {
            pagerank_step(&rank, &mut next_rank, &row_ptr, &col_idx);
        } else {
            pagerank_step(&next_rank, &mut rank, &row_ptr, &col_idx);
        }
    }

    let mut checksum: f64 = 0.0;
    for v in 0..V {
        let w = ((v % 97) + 1) as f64;
        checksum = checksum + rank[v] * w * 1000000.0;
    }
    println!("{}", checksum as i64);
}
