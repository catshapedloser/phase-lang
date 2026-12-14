#include "../../runtime/phase_rt.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    double x;
    int64_t y;
} c_pair_t;

typedef struct {
    double a;
    double b;
} c_hfa2_t;

typedef struct {
    int64_t a;
    int64_t b;
    int64_t c;
} c_big3_t;

int64_t c_add_scaled(int64_t a, int64_t b, int64_t scale) {
    return (a + b) * scale;
}

bool c_flip_bool(bool b) {
    return !b;
}

double c_sum_ptr(const double *p, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += p[i];
    }
    return acc;
}

void c_scale_mut_ptr(double *p, size_t n, double factor) {
    for (size_t i = 0; i < n; ++i) {
        p[i] *= factor;
    }
}

double c_sum_slice(phase_slice_t s) {
    const double *p = (const double *)s.ptr;
    double acc = 0.0;
    for (size_t i = 0; i < s.len; ++i) {
        acc += p[i];
    }
    return acc;
}

c_pair_t c_transform_pair(c_pair_t p) {
    c_pair_t out = { p.x * 2.0 + 1.0, p.y + 10 };
    return out;
}

c_hfa2_t c_transform_hfa2(c_hfa2_t h) {
    c_hfa2_t out = { h.a + h.b, h.a - h.b };
    return out;
}

c_big3_t c_transform_big3(c_big3_t b) {
    c_big3_t out = { b.a + 1, b.b + 2, b.c + 3 };
    return out;
}
