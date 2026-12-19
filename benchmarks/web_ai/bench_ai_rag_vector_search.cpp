#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

constexpr size_t N_DOCS = 32768;
constexpr size_t DIM = 64;
constexpr size_t N_QUERIES = 16;

static void build_corpus(std::vector<double> &docs,
                         std::vector<double> &doc_norms,
                         std::vector<double> &queries) {
  for (size_t i = 0; i < N_DOCS; i++) {
    size_t base = i * DIM;
    double ss = 0.0;
    size_t im97 = i % 97;
    for (size_t d = 0; d < DIM; d++) {
      size_t dm13 = d % 13;
      size_t h = (i * 131 + d * 17 + im97 * dm13 + 7) % 251;
      double val = (static_cast<double>(h) - 125.0) * 0.008;
      docs[base + d] = val;
      ss += val * val;
    }
    doc_norms[i] = std::sqrt(ss);
  }

  for (size_t q = 0; q < N_QUERIES; q++) {
    size_t q_base = q * DIM;
    size_t qm7 = q % 7;
    for (size_t d = 0; d < DIM; d++) {
      size_t dm19 = d % 19;
      size_t hq = (q * 193 + d * 29 + qm7 * dm19 + 11) % 251;
      queries[q_base + d] = (static_cast<double>(hq) - 125.0) * 0.008;
    }
  }
}

static void rag_cosine_score(const std::vector<double> &docs,
                             const std::vector<double> &doc_norms,
                             const std::vector<double> &queries,
                             std::vector<double> &scores,
                             size_t q, double q_norm) {
  const double *__restrict dp = docs.data();
  const double *__restrict np = doc_norms.data();
  const double *__restrict qp = queries.data() + q * DIM;
  double *__restrict sp = scores.data();
  for (size_t i = 0; i < N_DOCS; i++) {
    const double *row = dp + i * DIM;
    double dot = 0.0;
    for (size_t d = 0; d < DIM; d++) {
      dot += row[d] * qp[d];
    }
    sp[i] = dot / (np[i] * q_norm);
  }
}

int main() {
  std::vector<double> docs(N_DOCS * DIM);
  std::vector<double> doc_norms(N_DOCS);
  std::vector<double> queries(N_QUERIES * DIM);
  std::vector<double> scores(N_DOCS);

  build_corpus(docs, doc_norms, queries);

  int64_t checksum = 0;
  for (size_t q = 0; q < N_QUERIES; q++) {
    size_t q_base = q * DIM;
    double q_ss = 0.0;
    for (size_t d = 0; d < DIM; d++) {
      double qv = queries[q_base + d];
      q_ss += qv * qv;
    }
    double q_norm = std::sqrt(q_ss);

    rag_cosine_score(docs, doc_norms, queries, scores, q, q_norm);

    size_t best_idx = 0;
    double best_score = scores[0];
    double sum_scores = 0.0;
    for (size_t i = 0; i < N_DOCS; i++) {
      double sc = scores[i];
      sum_scores += sc;
      if (sc > best_score) {
        best_score = sc;
        best_idx = i;
      }
    }
    int64_t q_best = static_cast<int64_t>(best_score * 1000000.0);
    double mean_score = sum_scores / 32768.0;
    int64_t q_mean = static_cast<int64_t>(mean_score * 1000000.0);
    checksum += static_cast<int64_t>(best_idx) * 1000003LL + q_best + q_mean;
  }

  std::cout << checksum << "\n";
  return 0;
}
