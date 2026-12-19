#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define V 65536
#define D 12
#define E (V * D)
#define ITERS 30

static void build_csr(size_t *row_ptr, size_t *col_idx) {
    for (size_t v = 0; v < V; v++) {
        size_t base = v * D;
        row_ptr[v] = base;
        for (size_t k = 0; k < D; k++) {
            col_idx[base + k] = (size_t)(((uint64_t)v * 2654435761ULL + (uint64_t)k * 40503ULL) & 65535ULL);
        }
    }
    row_ptr[V] = E;
}

static void pagerank_step(
    const double * __restrict rank,
    double * __restrict next_rank,
    const size_t * __restrict row_ptr,
    const size_t * __restrict col_idx
) {
    const double damp = 0.85;
    const double base = 0.15 / 65536.0;
    const double inv_deg = 1.0 / 12.0;

    for (size_t v = 0; v < V; v++) {
        size_t start = row_ptr[v];
        size_t end = row_ptr[v + 1];
        double sum = 0.0;
        for (size_t e = start; e < end; e++) {
            size_t u = col_idx[e];
            sum = sum + rank[u] * inv_deg;
        }
        next_rank[v] = base + damp * sum;
    }
}

int main(void) {
    size_t *row_ptr = (size_t *)malloc((V + 1) * sizeof(size_t));
    size_t *col_idx = (size_t *)malloc(E * sizeof(size_t));
    double *rank = (double *)malloc(V * sizeof(double));
    double *next_rank = (double *)malloc(V * sizeof(double));
    if (!row_ptr || !col_idx || !rank || !next_rank) {
        return 1;
    }

    build_csr(row_ptr, col_idx);

    for (size_t v = 0; v < V; v++) {
        double r0 = (1.0 + (double)(v % 31) * 0.125) / 65536.0;
        rank[v] = r0;
        next_rank[v] = r0;
    }

    for (size_t iter = 0; iter < ITERS; iter++) {
        if ((iter % 2) == 0) {
            pagerank_step(rank, next_rank, row_ptr, col_idx);
        } else {
            pagerank_step(next_rank, rank, row_ptr, col_idx);
        }
    }

    double checksum = 0.0;
    for (size_t v = 0; v < V; v++) {
        double w = (double)((v % 97) + 1);
        checksum = checksum + rank[v] * w * 1000000.0;
    }
    printf("%lld\n", (long long)checksum);

    free(row_ptr);
    free(col_idx);
    free(rank);
    free(next_rank);
    return 0;
}
