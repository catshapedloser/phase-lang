# Side-by-Side Comparison: `03_graph_pagerank` (CSR Parallel PageRank Step)

| Metric | Phase (`phase.ph`) | Idiomatic Rust (`rust.rs`) | Idiomatic C++20 (`cpp.cpp`) |
|---|---|---|---|
| Total Lines | **27** | 52 (1.93x) | 62 (2.30x) |
| Non-Empty Lines | **27** | 49 (1.81x) | 59 (2.19x) |
| Non-Whitespace Chars | **424** | 958 (2.26x) | 1341 (3.16x) |
| Lexical Tokens | **198** | 439 (2.22x) | 571 (2.88x) |

## Why Phase Is Clearer & Faster to Author
- **O(1) lexical region scratch**: `region r { let next = alloc<f64>(n) in r ... }` allocates a flat cache-aligned scratch buffer and reclaims it deterministically at `}` with zero `malloc`/`free` overhead on hot loops.
- **No `thread::scope` / `chunks_mut` ceremony**: Two parallel phases (`par for` gather + fused `par reduce` residual/update) compose linearly with compiler-verified race freedom.
- **Explicit bounds contract**: `requires row_ptr.len == rank.len + 1 && out_deg.len == rank.len` eliminates inner-edge bounds checks.
