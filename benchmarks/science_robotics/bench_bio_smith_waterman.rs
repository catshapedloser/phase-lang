const N_PAIRS: usize = 2048;
const SEQ_LEN: usize = 128;
const ROW_LEN: usize = 129;
const DP_STRIDE: usize = 258;

fn align_pair(q: &[u8], r: &[u8], dp: &mut [i64]) -> i64 {
    for j in 0..ROW_LEN {
        dp[j] = 0;
        dp[ROW_LEN + j] = 0;
    }

    let mut best: i64 = 0;
    for i in 0..SEQ_LEN {
        let qb = q[i];
        let prev_base = if (i & 1) == 0 { 0 } else { ROW_LEN };
        let curr_base = if (i & 1) == 0 { ROW_LEN } else { 0 };
        dp[curr_base] = 0;
        let mut left: i64 = 0;

        for j in 0..SEQ_LEN {
            let sub: i64 = if qb == r[j] { 2 } else { -1 };
            let diag = dp[prev_base + j] + sub;
            let up = dp[prev_base + j + 1] - 2;
            let lf = left - 2;

            let mut val: i64 = 0;
            if diag > val {
                val = diag;
            }
            if up > val {
                val = up;
            }
            if lf > val {
                val = lf;
            }

            dp[curr_base + j + 1] = val;
            left = val;
            if val > best {
                best = val;
            }
        }
    }
    best
}

fn main() {
    let total_bases = N_PAIRS * SEQ_LEN;
    let dp_total = N_PAIRS * DP_STRIDE;

    let mut queries = vec![0u8; total_bases];
    let mut refs = vec![0u8; total_bases];
    let mut dp_buf = vec![0i64; dp_total];
    let mut best_scores = vec![0i64; N_PAIRS];

    let mut s: i64 = 305419896;
    for q in &mut queries {
        s = (s * 1664525 + 1013904223) % 4294967296;
        *q = ((s >> 24) & 3) as u8;
    }
    for r in &mut refs {
        s = (s * 1664525 + 1013904223) % 4294967296;
        *r = ((s >> 24) & 3) as u8;
    }

    for p in 0..N_PAIRS {
        let seq_base = p * SEQ_LEN;
        let dp_base = p * DP_STRIDE;
        best_scores[p] = align_pair(
            &queries[seq_base..seq_base + SEQ_LEN],
            &refs[seq_base..seq_base + SEQ_LEN],
            &mut dp_buf[dp_base..dp_base + DP_STRIDE],
        );
    }

    let mut checksum: i64 = 0;
    for p in 0..N_PAIRS {
        checksum += best_scores[p] * (p as i64 + 1);
    }

    println!("{checksum}");
}
