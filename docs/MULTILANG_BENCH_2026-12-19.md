# Multi-Language Columnar Query Benchmark (2026-12-19)

Live head-to-head benchmark on Apple Silicon (M5 Pro, macOS ARM64) evaluating `SELECT SUM(price * qty) FROM trades WHERE price > 50.0` over `N = 16,777,216` rows (`128 MB` SoA scan). Every target was warmed up once and timed across 5 runs (median reported).

![Columnar Query Multi-Language Benchmark](benchmarks_columnar_2026-12-19.svg)

| Target | Median (ms) | Effective BW | Ratio vs Phase NEON | Exact Checksum |
| --- | ---: | ---: | ---: | ---: |
| **Phase NEON (`runtime/phase_hft_db.c`)** | **1.814** | **73.99 GB/s** | **1.00x** | `5605680736.00` |
| C++ (`clang++ -std=c++17 -O3`) | 9.137 | 14.69 GB/s | 5.04x slower | `5605680736.00` |
| Rust (`rustc -C opt-level=3`) | 9.137 | 14.69 GB/s | 5.04x slower | `5605680736.00` |
| C (`clang -std=c11 -O3`) | 9.180 | 14.62 GB/s | 5.06x slower | `5605680736.00` |
| Go (`go build`) | 9.219 | 14.56 GB/s | 5.08x slower | `5605680736.00` |
| Python / NumPy 2.0.2 | 15.327 | 8.76 GB/s | 8.45x slower | `5605680736.00` |
| Node.js V8 (`Float32Array`) | 24.151 | 5.56 GB/s | 13.31x slower | `5605680736.00` |

## Honest Proof Boundaries

- Phase NEON uses explicit branchless ARM64-NEON (`vcgtq_f32` + `vbslq_f32` + `vfmaq_f32`) with periodic f64 folding every 65,536 rows.
- C, C++, Rust, Go, and Node.js baselines use idiomatic scalar loops with a branch on `price[i] > 50.0` (so this measures branchless SIMD vs scalar loop codegen, not hand-written NEON in every language).
- NumPy uses vectorized boolean masking (`p[m]`) plus `np.dot` in `float64`, which allocates intermediate filtered arrays.
- Swift, Java, and .NET are installed on this host and queued for the next benchmark wave; Zig and Julia are not currently installed.
