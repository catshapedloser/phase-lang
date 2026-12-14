# Side-by-Side Comparison: `05_vqe_hybrid` (Hybrid Classical-Quantum VQE Loop)

| Metric | Phase (`phase.ph`) | Idiomatic Rust (`rust.rs`) | Idiomatic C++20 (`cpp.cpp`) |
|---|---|---|---|
| Total Lines | **27** | 112 (4.15x) | 102 (3.78x) |
| Non-Empty Lines | **25** | 101 (4.04x) | 94 (3.76x) |
| Non-Whitespace Chars | **492** | 2328 (4.73x) | 2772 (5.63x) |
| Lexical Tokens | **211** | 1097 (5.20x) | 1145 (5.43x) |

## Why Phase Is Clearer & Faster to Author
- **Unified quantum-classical type safety**: `qkernel` enforces `lin` ownership on `qreg<2>` (`h`/`rz`/`cnot` take disjoint `&mut q[0], &mut q[1]`; `measure_all(q)` consumes `q` exactly once) while emitting verified OpenQASM 3.0 and CUDA-Q.
- **Exact entangled VQE without statevector boilerplate**: `h(&mut q[0]); rz(&mut q[0], theta); cnot(&mut q[0], &mut q[1]); h(&mut q[0]); h(&mut q[1]);` yields $\langle Z_0 Z_1\rangle = \cos(\theta)$ and parameter-shift gradient $-\sin(\theta)$, replacing 70+ lines of complex statevector gates, CDF sampling, SplitMix64 PRNG, and thread pools in Rust and C++.
