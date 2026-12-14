# Side-by-Side Comparison: `02_matmul_tile` (Tiled Parallel Matrix Multiply)

| Metric | Phase (`phase.ph`) | Idiomatic Rust (`rust.rs`) | Idiomatic C++20 (`cpp.cpp`) |
|---|---|---|---|
| Total Lines | **15** | 41 (2.73x) | 45 (3.00x) |
| Non-Empty Lines | **15** | 40 (2.67x) | 44 (2.93x) |
| Non-Whitespace Chars | **215** | 869 (4.04x) | 1166 (5.42x) |
| Lexical Tokens | **133** | 422 (3.17x) | 527 (3.96x) |

## Why Phase Is Clearer & Faster to Author
- **Schedule-separated optimization**: `#gpu` and `#tile(64, 64)` attach hardware-tiling and GPU/SIMD lowering intent directly to the kernel without tangling business math into 6 nested `i-p-j` tile-bound loops.
- **Injective disjointness & zero-size safety**: `par for i in 0..m` handles `m == 0` gracefully and proves disjoint writes to `c[i * n + j]` without `chunks_mut(0)` panics or manual thread-pool partitioning.
- **Agent-mutatable schedule**: Stage 3/5 optimizers can search `#tile(32, 32)` vs `#tile(64, 64)` without rewriting loop bounds.
