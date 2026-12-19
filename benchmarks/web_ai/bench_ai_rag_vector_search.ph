#simd
#tile(64)
pub fn build_corpus(
  docs: &mut [f64],
  doc_norms: &mut [f64],
  queries: &mut [f64]
)
  requires docs.len == 2097152 && doc_norms.len == 32768 && queries.len == 1024
{
  par for i in 0usize..32768usize {
    let base: usize = i * 64usize
    let mut ss: f64 = 0.0
    let im97: usize = i % 97usize
    for d in 0usize..64usize {
      let dm13: usize = d % 13usize
      let h: usize = (i * 131usize + d * 17usize + im97 * dm13 + 7usize) % 251usize
      let val: f64 = ((h as f64) - 125.0) * 0.008
      docs[base + d] = val
      ss += val * val
    }
    doc_norms[i] = sqrt(ss)
  }

  for q in 0usize..16usize {
    let q_base: usize = q * 64usize
    let qm7: usize = q % 7usize
    for d in 0usize..64usize {
      let dm19: usize = d % 19usize
      let hq: usize = (q * 193usize + d * 29usize + qm7 * dm19 + 11usize) % 251usize
      queries[q_base + d] = ((hq as f64) - 125.0) * 0.008
    }
  }
}

#simd
#tile(64)
pub fn rag_cosine_score(
  docs: &[f64],
  doc_norms: &[f64],
  queries: &[f64],
  scores: &mut [f64],
  q: usize,
  q_norm: f64
)
  requires docs.len == 2097152 && doc_norms.len == 32768 && queries.len == 1024 && scores.len == 32768 && q < 16
{
  let q_base: usize = q * 64usize
  par for i in 0usize..32768usize {
    let doc_base: usize = i * 64usize
    let mut dot: f64 = 0.0
    for d in 0usize..64usize {
      dot += docs[doc_base + d] * queries[q_base + d]
    }
    scores[i] = dot / (doc_norms[i] * q_norm)
  }
}

pub fn main() {
  region r {
    let n_docs: usize = 32768
    let dim: usize = 64
    let n_queries: usize = 16

    let docs = alloc<f64>(2097152usize) in r
    let doc_norms = alloc<f64>(32768usize) in r
    let queries = alloc<f64>(1024usize) in r
    let scores = alloc<f64>(32768usize) in r

    build_corpus(docs, doc_norms, queries)

    let mut checksum: i64 = 0i64
    for q in 0usize..n_queries {
      let q_base: usize = q * dim
      let mut q_ss: f64 = 0.0
      for d in 0usize..dim {
        let qv: f64 = queries[q_base + d]
        q_ss += qv * qv
      }
      let q_norm: f64 = sqrt(q_ss)

      rag_cosine_score(docs, doc_norms, queries, scores, q, q_norm)

      let mut best_idx: usize = 0usize
      let mut best_score: f64 = scores[0usize]
      let mut sum_scores: f64 = 0.0
      for i in 0usize..n_docs {
        let sc: f64 = scores[i]
        sum_scores += sc
        if sc > best_score {
          best_score = sc
          best_idx = i
        }
      }
      let q_best: i64 = (best_score * 1000000.0) as i64
      let mean_score: f64 = sum_scores / 32768.0
      let q_mean: i64 = (mean_score * 1000000.0) as i64
      checksum = checksum + (best_idx as i64) * 1000003i64 + q_best + q_mean
    }

    print_i64(checksum)
  }
}
