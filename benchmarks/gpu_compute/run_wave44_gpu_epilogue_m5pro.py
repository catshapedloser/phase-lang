#!/usr/bin/env python3
"""Wave 44 (:55 GPU Compute & Compilers) - 8-Language Apple M5 Pro Fused Epilogue Showdown.

Workload: N = 16,777,216 float32 elements, single-pass fused:
  v = 1.25f * x[i] + b[i]
  y[i] = v > 0.0f ? v : 0.01f * v
  l2_sq += double(y[i]) * double(y[i])
Verified with exact FNV-1a64 checksum over lrintf(y[i] * 1024.0f) across all 8 languages.
"""
import json
import os
import statistics
import subprocess
import tempfile
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUT_JSON = os.path.join(os.path.dirname(__file__), "wave44_m5pro_results.json")
N = 16777216
EXPECTED_CHK = "1cb1ce19316c7122"
ITERS = 5
WARMUPS = 2

def bench_cmd(cmd):
    for _ in range(WARMUPS):
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    times = []
    chk = None
    for _ in range(ITERS):
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        line = r.stdout.strip().splitlines()[-1]
        parts = dict(kv.split("=") for kv in line.split())
        times.append(float(parts["ms"]))
        chk = parts["chk"]
    assert chk == EXPECTED_CHK, f"{cmd}: expected {EXPECTED_CHK}, got {chk}"
    return {
        "median_ms": round(statistics.median(times), 3),
        "min_ms": round(min(times), 3),
        "max_ms": round(max(times), 3),
        "runs_ms": [round(t, 3) for t in times],
        "checksum": chk,
    }

PHASE_DRIVER = r'''
#include "phase_gpu_kernel_simd.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
static void fill_det(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)((int32_t)(s >> 8) - (1 << 23))) / (float)(1 << 23);
    }
}
int main(void) {
    size_t N = 16777216;
    float *x = malloc(N * sizeof(float));
    float *b = malloc(N * sizeof(float));
    float *y = malloc(N * sizeof(float));
    fill_det(x, N, 1337u);
    fill_det(b, N, 7331u);
    (void)phase_gpu_saxpy_relu_l2_par(x, b, y, N, 1.25f, 0.01f);
    double t0 = now_ms();
    volatile double l2 = phase_gpu_saxpy_relu_l2_par(x, b, y, N, 1.25f, 0.01f);
    double dt = now_ms() - t0;
    (void)l2;
    uint64_t chk = phase_gpu_checksum_f32(y, N);
    printf("ms=%.4f chk=%016llx\n", dt, (unsigned long long)chk);
    free(x); free(b); free(y);
    return 0;
}
'''

C_SRC = r'''
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
static void fill_det(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = ((float)((int32_t)(s >> 8) - (1 << 23))) / (float)(1 << 23);
    }
}
int main(void) {
    size_t N = 16777216;
    float *x = malloc(N * sizeof(float));
    float *b = malloc(N * sizeof(float));
    float *y = malloc(N * sizeof(float));
    fill_det(x, N, 1337u);
    fill_det(b, N, 7331u);
    for (size_t i = 0; i < N; ++i) y[i] = 0.0f;
    double t0 = now_ms();
    double acc = 0.0;
    for (size_t i = 0; i < N; ++i) {
        float v = 1.25f * x[i] + b[i];
        float r = (v > 0.0f) ? v : (0.01f * v);
        y[i] = r;
        acc += (double)r * (double)r;
    }
    double dt = now_ms() - t0;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < N; ++i) {
        int32_t q = (int32_t)lrintf(y[i] * 1024.0f);
        h ^= (uint64_t)(uint32_t)q;
        h *= 1099511628211ULL;
    }
    volatile double sink = acc; (void)sink;
    printf("ms=%.4f chk=%016llx\n", dt, (unsigned long long)h);
    free(x); free(b); free(y);
    return 0;
}
'''

CPP_SRC = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <vector>

static double now_ms() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) * 1e-6;
}
static void fill_det(std::vector<float> &buf, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < buf.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23);
    }
}
int main() {
    size_t N = 16777216;
    std::vector<float> x(N), b(N), y(N, 0.0f);
    fill_det(x, 1337u);
    fill_det(b, 7331u);
    for (size_t i = 0; i < N; ++i) y[i] = 0.0f;
    double t0 = now_ms();
    double acc = 0.0;
    for (size_t i = 0; i < N; ++i) {
        float v = 1.25f * x[i] + b[i];
        float r = (v > 0.0f) ? v : (0.01f * v);
        y[i] = r;
        acc += double(r) * double(r);
    }
    double dt = now_ms() - t0;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < N; ++i) {
        int32_t q = int32_t(std::lrintf(y[i] * 1024.0f));
        h ^= uint64_t(uint32_t(q));
        h *= 1099511628211ULL;
    }
    volatile double sink = acc; (void)sink;
    std::printf("ms=%.4f chk=%016llx\n", dt, (unsigned long long)h);
    return 0;
}
'''

RS_SRC = r'''
use std::time::Instant;
fn fill_det(buf: &mut [f32], mut s: u32) {
    for v in buf.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = (((s >> 8) as i32) - (1 << 23)) as f32 / ((1 << 23) as f32);
    }
}
fn main() {
    let n = 16_777_216usize;
    let mut x = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let mut y = vec![0.0f32; n];
    fill_det(&mut x, 1337);
    fill_det(&mut b, 7331);
    let t0 = Instant::now();
    let mut acc = 0.0f64;
    for i in 0..n {
        let v = 1.25f32.mul_add(x[i], b[i]);
        let r = if v > 0.0 { v } else { 0.01f32 * v };
        y[i] = r;
        let rd = r as f64;
        acc += rd * rd;
    }
    let dt = t0.elapsed().as_secs_f64() * 1000.0;
    let mut h: u64 = 14695981039346656037u64;
    for &v in &y {
        let q = (v * 1024.0f32).round_ties_even() as i32;
        h ^= q as u32 as u64;
        h = h.wrapping_mul(1099511628211u64);
    }
    std::hint::black_box(acc);
    println!("ms={:.4} chk={:016x}", dt, h);
}
'''

GO_SRC = r'''
package main
import (
    "fmt"
    "math"
    "time"
)
func fillDet(buf []float32, s uint32) {
    for i := range buf {
        s = s*1664525 + 1013904223
        buf[i] = float32(int32(s>>8)-(1<<23)) / float32(1<<23)
    }
}
func main() {
    n := 16777216
    x := make([]float32, n)
    b := make([]float32, n)
    y := make([]float32, n)
    fillDet(x, 1337)
    fillDet(b, 7331)
    t0 := time.Now()
    var acc float64
    for i := 0; i < n; i++ {
        v := float32(math.FMA(1.25, float64(x[i]), float64(b[i])))
        r := v
        if v <= 0 { r = float32(0.01) * v }
        y[i] = r
        rd := float64(r)
        acc += rd * rd
    }
    dt := float64(time.Since(t0).Nanoseconds()) * 1e-6
    var h uint64 = 14695981039346656037
    for i := 0; i < n; i++ {
        q := int32(math.RoundToEven(float64(y[i] * 1024.0)))
        h ^= uint64(uint32(q))
        h *= 1099511628211
    }
    _ = acc
    fmt.Printf("ms=%.4f chk=%016x\n", dt, h)
}
'''

SWIFT_SRC = r'''
import Foundation
let n = 16_777_216
var x = [Float](repeating: 0, count: n)
var b = [Float](repeating: 0, count: n)
var y = [Float](repeating: 0, count: n)
func fill(_ a: inout [Float], _ seed: UInt32) {
    var s = seed
    for i in 0..<a.count {
        s = s &* 1664525 &+ 1013904223
        a[i] = Float(Int32(s >> 8) - (1 << 23)) / Float(1 << 23)
    }
}
fill(&x, 1337)
fill(&b, 7331)
let t0 = DispatchTime.now().uptimeNanoseconds
var acc: Double = 0
for i in 0..<n {
    let v = b[i].addingProduct(Float(1.25), x[i])
    let r = v > 0 ? v : Float(0.01) * v
    y[i] = r
    let rd = Double(r)
    acc += rd * rd
}
let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) * 1e-6
var h: UInt64 = 14695981039346656037
for i in 0..<n {
    let q = Int32((y[i] * 1024.0).rounded(.toNearestOrEven))
    h ^= UInt64(UInt32(bitPattern: q))
    h = h &* 1099511628211
}
print(String(format: "ms=%.4f chk=%016llx", dt, h))
'''

JS_SRC = r'''
const N = 16777216;
const x = new Float32Array(N);
const b = new Float32Array(N);
const y = new Float32Array(N);
function fill(a, seed) {
  let s = seed >>> 0;
  for (let i = 0; i < N; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    a[i] = ((s >>> 8) - 8388608) / 8388608;
  }
}
fill(x, 1337);
fill(b, 7331);
const alpha = Math.fround(1.25);
const slope = Math.fround(0.01);
const t0 = performance.now();
let acc = 0.0;
for (let i = 0; i < N; i++) {
  const v = Math.fround(alpha * x[i] + b[i]);
  const r = v > 0 ? v : Math.fround(slope * v);
  y[i] = r;
  acc += r * r;
}
const dt = performance.now() - t0;
// Round-to-nearest-even matching lrintf
function rne(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return (f & 1) ? f + 1 : f;
}
let h = 14695981039346656037n;
const P = 1099511628211n;
const M = 0xffffffffffffffffn;
for (let i = 0; i < N; i++) {
  const q = rne(y[i] * 1024.0) | 0;
  h = ((h ^ BigInt(q >>> 0)) * P) & M;
}
void acc;
console.log(`ms=${dt.toFixed(4)} chk=${h.toString(16).padStart(16, '0')}`);
'''

def main():
    results = {}
    with tempfile.TemporaryDirectory() as td:
        def w(name, text):
            p = os.path.join(td, name)
            with open(p, "w") as f:
                f.write(text)
            return p

        # Build all native targets
        p_phase = w("phase_drv.c", PHASE_DRIVER)
        b_phase = os.path.join(td, "b_phase")
        subprocess.run([
            "clang", "-O3", "-mcpu=native", "-std=c11",
            "-I", os.path.join(REPO, "runtime"),
            os.path.join(REPO, "runtime/phase_gpu_kernel_simd.c"),
            p_phase, "-lm", "-o", b_phase
        ], check=True)

        p_c = w("c_drv.c", C_SRC)
        b_c = os.path.join(td, "b_c")
        subprocess.run(["clang", "-O3", "-mcpu=native", "-std=c11", p_c, "-lm", "-o", b_c], check=True)

        p_cpp = w("cpp_drv.cpp", CPP_SRC)
        b_cpp = os.path.join(td, "b_cpp")
        subprocess.run(["clang++", "-O3", "-mcpu=native", "-std=c++20", p_cpp, "-o", b_cpp], check=True)

        p_rs = w("rs_drv.rs", RS_SRC)
        b_rs = os.path.join(td, "b_rs")
        subprocess.run(["rustc", "-O", "-C", "opt-level=3", "-C", "target-cpu=native", p_rs, "-o", b_rs], check=True)

        p_go = w("go_drv.go", GO_SRC)
        b_go = os.path.join(td, "b_go")
        subprocess.run(["go", "build", "-o", b_go, p_go], check=True)

        p_sw = w("sw_drv.swift", SWIFT_SRC)
        b_sw = os.path.join(td, "b_sw")
        subprocess.run(["swiftc", "-O", p_sw, "-o", b_sw], check=True)

        p_js = w("js_drv.js", JS_SRC)

        runners = [
            ("Phase (NEON+GCD 18c)", [b_phase]),
            ("C (clang 21 -O3, 1T)", [b_c]),
            ("C++20 (clang++ 21 -O3, 1T)", [b_cpp]),
            ("Rust (rustc -O3, 1T)", [b_rs]),
            ("Swift 6.4.2 (-O, 1T)", [b_sw]),
            ("Go 1.27.1 (1T)", [b_go]),
            ("Bun 1.4.2 (1T)", ["bun", p_js]),
            ("Node.js v24 (1T)", ["node", p_js]),
        ]
        for label, cmd in runners:
            print(f"Running {label}...", flush=True)
            results[label] = bench_cmd(cmd)
            print(f"  {label}: median={results[label]['median_ms']:.3f} ms chk={results[label]['checksum']}", flush=True)

    phase_ms = results["Phase (NEON+GCD 18c)"]["median_ms"]
    for label, d in results.items():
        d["phase_speedup"] = round(d["median_ms"] / phase_ms, 2)

    payload = {
        "wave": 44,
        "lane": ":55 GPU Compute & Compilers",
        "hardware": "Apple M5 Pro (18 cores, 48.0 GB unified memory, macOS ARM64)",
        "workload": "Fused SAXPY + LeakyReLU + L2^2, N=16,777,216 float32",
        "expected_checksum": EXPECTED_CHK,
        "iters": ITERS,
        "warmups": WARMUPS,
        "results": results,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {OUT_JSON}")

if __name__ == "__main__":
    main()
