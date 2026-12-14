# Side-by-Side Comparison: `04_mps_autodiff` (Low-Rank Tensor Contraction & Autodiff)

| Metric | Phase (`phase.ph`) | Idiomatic Rust (`rust.rs`) | Idiomatic C++20 (`cpp.cpp`) |
|---|---|---|---|
| Total Lines | **35** | 77 (2.20x) | 79 (2.26x) |
| Non-Empty Lines | **34** | 76 (2.24x) | 77 (2.26x) |
| Non-Whitespace Chars | **552** | 1102 (2.00x) | 1619 (2.93x) |
| Lexical Tokens | **289** | 648 (2.24x) | 859 (2.97x) |

## Why Phase Is Clearer & Faster to Author
- **First-class tensor contraction**: `contract(a[l, p, m] * b[m, q, r] -> [l, r, p, q])` and `flat @ h` replace 5-level nested index arithmetic with declarative Einstein index notation that Stage 3/4 optimizes for contraction order and SIMD/Metal dispatch.
- **Region-scoped AD with zero hidden heap allocations**: `region r { let (e, ga) = grad(|x| mps_bond_energy(x, b, h, chi), a) ... }` allocates `psi`, `hpsi`, and gradient tensor `ga` in the caller's lexical `region r` and reclaims them in `O(1)` at `}`, eliminating 40+ lines of hand-derived adjoint contraction loops and `Vec`/`std::vector` heap churn.
