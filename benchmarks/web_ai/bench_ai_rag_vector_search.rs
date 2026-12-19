const N_DOCS: usize = 32768;
const DIM: usize = 64;
const N_QUERIES: usize = 16;

fn build_corpus(docs: &mut [f64], doc_norms: &mut [f64], queries: &mut [f64]) {
    for i in 0..N_DOCS {
        let base = i * DIM;
        let mut ss = 0.0_f64;
        let im97 = i % 97;
        for d in 0..DIM {
            let dm13 = d % 13;
            let h = (i * 131 + d * 17 + im97 * dm13 + 7) % 251;
            let val = (h as f64 - 125.0) * 0.008;
            docs[base + d] = val;
            ss += val * val;
        }
        doc_norms[i] = ss.sqrt();
    }

    for q in 0..N_QUERIES {
        let q_base = q * DIM;
        let qm7 = q % 7;
        for d in 0..DIM {
            let dm19 = d % 19;
            let hq = (q * 193 + d * 29 + qm7 * dm19 + 11) % 251;
            queries[q_base + d] = (hq as f64 - 125.0) * 0.008;
        }
    }
}

fn rag_cosine_score(
    docs: &[f64],
    doc_norms: &[f64],
    queries: &[f64],
    scores: &mut [f64],
    q: usize,
    q_norm: f64,
) {
    let q_base = q * DIM;
    let q_slice = &queries[q_base..q_base + DIM];
    for i in 0..N_DOCS {
        let doc_base = i * DIM;
        let doc_slice = &docs[doc_base..doc_base + DIM];
        let mut dot = 0.0_f64;
        for d in 0..DIM {
            dot += doc_slice[d] * q_slice[d];
        }
        scores[i] = dot / (doc_norms[i] * q_norm);
    }
}

fn main() {
    let mut docs = vec![0.0_f64; N_DOCS * DIM];
    let mut doc_norms = vec![0.0_f64; N_DOCS];
    let mut queries = vec![0.0_f64; N_QUERIES * DIM];
    let mut scores = vec![0.0_f64; N_DOCS];

    build_corpus(&mut docs, &mut doc_norms, &mut queries);

    let mut checksum: i64 = 0;
    for q in 0..N_QUERIES {
        let q_base = q * DIM;
        let mut q_ss = 0.0_f64;
        for d in 0..DIM {
            let qv = queries[q_base + d];
            q_ss += qv * qv;
        }
        let q_norm = q_ss.sqrt();

        rag_cosine_score(&docs, &doc_norms, &queries, &mut scores, q, q_norm);

        let mut best_idx: usize = 0;
        let mut best_score: f64 = scores[0];
        let mut sum_scores: f64 = 0.0;
        for i in 0..N_DOCS {
            let sc = scores[i];
            sum_scores += sc;
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        let q_best = (best_score * 1_000_000.0) as i64;
        let mean_score = sum_scores / 32768.0;
        let q_mean = (mean_score * 1_000_000.0) as i64;
        checksum += (best_idx as i64) * 1_000_003 + q_best + q_mean;
    }

    println!("{}", checksum);
}
