# Multi-Language Benchmarks & Visuals (2026-12-19)

![Columnar Query Multi-Language Benchmark on Apple M5 Pro](benchmarks_multilang_wave_2026-12-19.svg)

## 1. Live 8-Language `columnar_query` Head-to-Head

Workload: `SUM(price * qty) WHERE price > 50.0` over `N=16,777,216` rows (`128 MiB`, `price[i] = i % 100`, `qty[i] = 1.0 + (i % 7) * 0.25`). Best of 5 iterations on Apple M5 Pro, single-threaded.

| Language / Runtime | Best Time (ms) | Eff. Bandwidth (GB/s) | vs Phase NEON | Checksum `sum` |
| --- | --- | --- | --- | --- |
| Phase C11 16-wide NEON (`e9ec6de`) | 1.167 | 115.0 | 1.00x | `1078983649.5` |
| Bun (JSC JIT) | 6.002 | 22.4 | 5.14x slower | `1078983650.5` |
| Go (`go build`) | 7.215 | 18.6 | 6.18x slower | `1078983650.5` |
| C (`clang -O3` scalar) | 7.257 | 18.5 | 6.22x slower | `1078983650.5` |
| C++ (`clang++ -std=c++20 -O3`) | 7.271 | 18.5 | 6.23x slower | `1078983650.5` |
| Rust (`rustc -O`) | 7.272 | 18.5 | 6.23x slower | `1078983650.5` |
| Swift (`swiftc -O`) | 7.363 | 18.2 | 6.31x slower | `1078983650.5` |
| Node.js (V8) | 17.678 | 7.6 | 15.15x slower | `1078983650.5` |

## 2. Verified 2026-12-19 Optimization Wave Summary

| Commit | Module | Before | After | Gain |
| --- | --- | --- | --- | --- |
| `bc9dbde` | `runtime/phase_sec_crypto.c` (ChaCha20 16 MiB) | `21.30 ms (751.0 MiB/s)` | `12.02 ms (1331.2 MiB/s)` | `1.77x (+77.3%)` |
| `e9ec6de` | `runtime/phase_hft_db.c` (Columnar 128 MiB) | `1.90 ms (70.5 GB/s)` | `1.18 ms (113.4 GB/s)` | `1.61x (+60.9%)` |
| `ac60fbe` | `runtime/phase_llm_moe.c` (Sparse MoE 20k tok) | `66.96 ms (298.7k tok/s)` | `59.39 ms (336.8k tok/s)` | `+12.8% tok/s` |
| `ae1fd39` | `runtime/phase_gpu_kernels.metal` + NEON | `8 barriers / 4.534 ms` | `2 barriers / 4.389 ms` | `-75% barriers, +3.3% CPU` |

## 3. Honest Proof Boundaries

- The `1.167 ms` Phase NEON kernel accumulates per-lane products in `float32` and folds into `double` every `65,536` rows (`rel_err = 9.3e-10`, sum `1078983649.5` vs `1078983650.5`).
- The C, C++, Rust, Go, Swift, Node, and Bun baselines use idiomatic scalar branches (`if (p > 50.0)`) rather than hand-written SIMD intrinsics; this chart measures Phase's branchless 16-wide NEON kernel against naive cross-language scalar loops.
- All runs are single-threaded on Apple M5 Pro. Java, C#, Julia, Fortran, Zig, and Mojo toolchains were not installed in this shell environment and are excluded rather than estimated.
