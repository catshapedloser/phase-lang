# Phase Language Runtime Benchmarks and Quickstart

All numbers below were measured on Apple Silicon (M5 Pro, macOS ARM64) using the exact commands listed in each section. No em dashes, en dashes, or speculative figures are included.

## Quickstart

Check that `phasec` points to the release build in this repository:

```bash
which phasec
phasec check examples/stage2/01_compute_matmul_dot.ph
```

Run the cross-platform target verifier (macOS ARM64 native, iOS ARM64 device SDK, iOS Simulator ARM64, and freestanding WASM32 executed live in Node.js V8):

```bash
./scripts/verify_cross_targets.sh
```

Run the e-graph superoptimizer test and benchmark suite:

```bash
cargo test -p phase-egraph --release
cargo test -p phase-egraph --release --test egraph_perf_bench -- --nocapture
```

## Verified Example Suite Status (`phasec check`)

Live check against `/Users/anastasia/phase-lang/target/release/phasec` (27 `.ph` files total, 130 ms wall time):

| Directory | Pass | Fail | Notes |
| --- | ---: | ---: | --- |
| `examples/agent_opt/` | 5 | 0 | Clean baseline examples |
| `examples/agent_opt/autotuned/` | 5 | 0 | Autotuned best variants |
| `examples/agent_opt/drafts/` | 0 | 5 | Intentional pre-repair draft fixtures |
| `examples/side_by_side/` | 5 | 0 | Multi-language side-by-side kernels |
| `examples/stage2/` | 4 | 0 | Compute, FFI, regions, ECS/ML |
| `examples/stage4/` | 3 | 0 | MPS GHZ, autodiff, VQE QASM |
| **Total** | **22** | **5** | 22/22 non-draft examples pass |

## Verified C11 Runtime and Compiler Benchmarks (2026-12-18)

| Commit | Module | Measured Result (Apple M5 Pro) | Sanitizers / Parity |
| --- | --- | --- | --- |
| `1af8996` | `runtime/phase_llm_kv_mtp.c` | `absorbed_f32` 63.7 -> 60.7 us/tok (16,480 tok/s, +4.9%); `ref` 1,628.5 -> 1,442.2 us/tok (+12.9%); `mla_i8` 84 B/tok (48.76x); MTP 4.00x tok/verify | `-Wall -Wextra -Werror`, ASan+UBSan PASS |
| `2b9a208` | `runtime/phase_hft_db.c` | L2 LOB 4.92 ns/op (1M ops); lock-free SPSC 566.3 M/s (1.77 ns/rt); NEON columnar query 16.77M rows (128 MB) 9.25 -> 1.68 ms (5.52x, 80.1 GB/s) | `-Wall -Wextra -Werror`, ASan+UBSan PASS |
| `66e0459` | `crates/phase-egraph/src/rewrite.rs` | `egraph_perf_bench` 5-run median 2,506.42 -> 2,411.18 us (-3.80%) | 27/27 release tests PASS, exact cost=944 |
| `31e63ae` | `scripts/verify_cross_targets.sh` | WASM32 freestanding binary 840 B matches macOS ARM64 native bit-exact (`0x332801d55ffce865`); iOS + iOS Sim libs 1,952 B each | macOS + Node.js V8 executed live |
| `cd1bce8` | `runtime/phase_gpu_kernel_simd.c` | `stencil2d_5pt` 1024x1024 NEON 0.243 -> 0.142 ms (1.71x SIMD speedup, fixed 0.66x regression) | `-Wall -Wextra -Werror`, ASan+UBSan PASS, chk `dce2bfe35d9f5db2` |
| `c945450` | `runtime/phase_llm_tools.c` | JSON FSM byte-level logit mask 257.3 ns/tok; 3/3 sandbox escapes blocked (shell injection, traversal, unregistered tool) | `-Wall -Wextra -Werror`, ASan+UBSan PASS |
| `032073e` | `runtime/phase_llm_tok_v2.c` | BPE V=2048 encode 3.04 -> 2.12 ms (1.43x) via 512 B active-token bitset; 10,000/10,000 fuzz lossless | `-Wall -Wextra -Werror`, ASan+UBSan PASS, CRCs unchanged |

## Honest Proof Boundaries

- **Executed live on M5 Pro**: All C11 runtime benchmarks above, `phase-egraph` release suite, `phasec check` on all 27 `.ph` examples, and freestanding WASM32 inside Node.js V8.
- **Cross-compiled and archived only**: iOS ARM64 device and iOS Simulator ARM64 static libraries (`1,952 B` each).
- **Not verified in this document**: Android NDK, Windows/Linux hardware execution, direct Metal/CUDA/Triton GPU kernel comparisons, cross-core TSan SPSC contention, and full JSON-Schema key/type validation.
