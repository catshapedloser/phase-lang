# Side-by-Side Comparison: `01_parallel_reduce` (Parallel Dot Product & Squared Norm)

| Metric | Phase (`phase.ph`) | Idiomatic Rust (`rust.rs`) | Idiomatic C++20 (`cpp.cpp`) |
|---|---|---|---|
| Total Lines | **11** | 25 (2.27x) | 38 (3.45x) |
| Non-Empty Lines | **10** | 23 (2.30x) | 36 (3.60x) |
| Non-Whitespace Chars | **130** | 510 (3.92x) | 825 (6.35x) |
| Lexical Tokens | **77** | 272 (3.53x) | 358 (4.65x) |

## Why Phase Is Clearer & Faster to Author
- **Native lock-free reduction**: `par reduce(+, 0.0) for i in 0..a.len` expresses parallel associative reduction in 1 line without `std::thread::scope`, chunk arithmetic, or manual partial-sum vectors.
- **Static contract**: `requires a.len == b.len` enables compile-time bounds elimination inside the parallel loop and machine-verifiable precondition checking.
- **Zero hidden allocations**: Unlike `Vec<JoinHandle>` / `std::vector<double>` partials in Rust/C++, Phase lowers `par reduce` directly to stack/SIMD registers + tree reduction.
