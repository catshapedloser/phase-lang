#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_DOCS 32768
#define DIM 64
#define N_QUERIES 16

static void build_corpus(double *restrict docs, double *restrict doc_norms,
                         double *restrict queries) {
  for (size_t i = 0; i < N_DOCS; i++) {
    size_t base = i * DIM;
    double ss = 0.0;
    size_t im97 = i % 97;
    for (size_t d = 0; d < DIM; d++) {
      size_t dm13 = d % 13;
      size_t h = (i * 131 + d * 17 + im97 * dm13 + 7) % 251;
      double val = ((double)h - 125.0) * 0.008;
      docs[base + d] = val;
      ss += val * val;
    }
    doc_norms[i] = sqrt(ss);
  }

  for (size_t q = 0; q < N_QUERIES; q++) {
    size_t q_base = q * DIM;
    size_t qm7 = q % 7;
    for (size_t d = 0; d < DIM; d++) {
      size_t dm19 = d % 19;
      size_t hq = (q * 193 + d * 29 + qm7 * dm19 + 11) % 251;
      queries[q_base + d] = ((double)hq - 125.0) * 0.008;
    }
  }
}

static void rag_cosine_score(const double *restrict docs,
                             const double *restrict doc_norms,
                             const double *restrict queries,
                             double *restrict scores,
                             size_t q, double q_norm) {
  size_t q_base = q * DIM;
  for (size_t i = 0; i < N_DOCS; i++) {
    size_t doc_base = i * DIM;
    double dot = 0.0;
    for (size_t d = 0; d < DIM; d++) {
      dot += docs[doc_base + d] * queries[q_base + d];
    }
    scores[i] = dot / (doc_norms[i] * q_norm);
  }
}

int main(void) {
  double *docs = (double *)malloc((size_t)N_DOCS * DIM * sizeof(double));
  double *doc_norms = (double *)malloc((size_t)N_DOCS * sizeof(double));
  double *queries = (double *)malloc((size_t)N_QUERIES * DIM * sizeof(double));
  double *scores = (double *)malloc((size_t)N_DOCS * sizeof(double));
  if (!docs || !doc_norms || !queries || !scores) {
    fprintf(stderr, "allocation failed\n");
    return 1;
  }

  build_corpus(docs, doc_norms, queries);

  int64_t checksum = 0;
  for (size_t q = 0; q < N_QUERIES; q++) {
    size_t q_base = q * DIM;
    double q_ss = 0.0;
    for (size_t d = 0; d < DIM; d++) {
      double qv = queries[q_base + d];
      q_ss += qv * qv;
    }
    double q_norm = sqrt(q_ss);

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
    int64_t q_best = (int64_t)(best_score * 1000000.0);
    double mean_score = sum_scores / 32768.0;
    int64_t q_mean = (int64_t)(mean_score * 1000000.0);
    checksum += (int64_t)best_idx * 1000003LL + q_best + q_mean;
  }

  printf("%lld\n", (long long)checksum);

  free(scores);
  free(queries);
  free(doc_norms);
  free(docs);
  return 0;
}
