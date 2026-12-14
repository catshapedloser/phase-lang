# Flagship Demo 3 — Phase Quantum Studio (`phasec` v2.1)

All three flagship workloads are written in **clean, idiomatic Phase `.ph` source with ZERO manual `extern "C"` quantum FFI** and compiled natively via `target/release/phasec`.

## Workloads

1. **`01_surface_code_d23_qec.ph`** — **1,057-Qubit (`d=23`) Rotated Surface Code QEC Studio**:
   - Pure Clifford `qkernel` (`qreg<1057>()`, `529` data qubits + `528` commuting CSS stabilizers: `242` bulk weight-4 Z + `22` boundary weight-2 Z + `242` bulk weight-4 X + `22` boundary weight-2 X).
   - Auto-detected by the Compile-Time Quantum Regime Classifier and lowered directly to the column-major bitpacked Aaronson-Gottesman Stabilizer Tableau (`phase_clifford_*`) with full runtime qubit bounds checking.
   - Verifies exact 528-stabilizer CSS syndrome detection (`8/8` flips on 2 X + 2 Z errors, `0` false positives), benchmarks 20 consecutive 528-stabilizer QEC cycles (**`1.270 ms/cycle`** 3-run median on Apple M5 Pro vs `1.071 ms/cycle` unchecked C++20 `-O3`), and runs a 150-trial physical-vs-logical error sweep (`p = 0.002..0.080`) with a greedy dual-lattice + rough-boundary decoder (`100%` syndrome clearance across all 150 trials, `P_L(0.002..0.050) = 0.00`, `P_L(0.080) = 0.16`).

2. **`02_vqe_12q_20q_qlicm_studio.ph`** — **12-Qubit & 20-Qubit Hybrid VQE + Automatic Q-LICM Walker-Vose + Wide `#mps(16)`**:
   - Auto-lowers `vqe_12q_*` and `vqe_20q_ansatz` (`2^20 = 1,048,576` amplitudes) to the stack-safe pooled ARMv8.3 `FCMA` fused-transpose engine (`phase_qreg_v4_fused_perm_pooled`) AND automatically hoists loop-invariant `for _shot in 0..10000` shot loops via **Compile-Time Q-LICM + 2-Level Block-Parallel Hierarchical Walker-Vose `O(1)` sampling**.
   - **Part 1 (12Q Exact Distribution & Pearson $\chi^2$)**: Exact closed-form energy `-5.1695` vs Q-LICM 10k-shot `-5.2568`; 64-bin Pearson $\chi^2 = 59.18$, Lanczos Gamma $p = 0.6134$.
   - **Part 2 (12Q VQE Optimizer, ~250k shots)**: Converges `0.0394 -> -16.9929` (exact ground `-17.0`) in **`4.264 ms`** (3-run median).
   - **Part 3 (20Q VQE Optimizer + Speedup Proof)**: Converges `-0.0107 -> -28.7384` (exact ground `-29.0`); 10,000 hoisted shots take **`9.272 ms`** (3-run median, best `6.660 ms`) vs **`8.220 ms`** for 1 unhoisted shot (`8,866x` median speedup, peak `9,584x`; **`4.69x`** faster than manually-hoisted C++20 `-O3` 16-chunk GCD `43.477 ms`, **`44,785x`** faster than unhoisted C++20 `-O3` GCD).
   - **Part 4 (Wide `#mps(16)` `N=26` + Negative Adaptive Check)**: Auto-lowers `mps_26q_ansatz(PI / 3.0)` (genuine entangled state, `max_chi = 2`, `trunc_err = 0.0`) to Mixed-Canonical MPS, and strictly refuses to hoist `adaptive_midcircuit_2q` (`if mz(&mut q[0]) { x(&mut q[1]) }`, `200/200` exact correlation).

3. **`03_qft16_zx_gridsynth.ph`** — **Authentic Untruncated `QFT-16` (`k = 2..=16`)**:
   - Compiled via `phasec qasm` with Graph-State ZX + Pre-Synthesis Z-Phase-Gadget Diagonal Merge + `BigInt` Ross-Selinger `Z[omega]` GridSynth + zero-dependency independent `ContinuousPhasePolyPathSum` & mod-8 `FeynmanPathSum` verifier:
     - `qft16_opt.qasm`: OpenQASM 3.0 validated, gates `624 -> 414` (`1Q` `376 -> 166`, `-55.9%`), `verify-equiv PASS (ContinuousPhasePolyPathSum, segments=17)`.
     - `qft16_opt_cudaq.cpp`: Verified with `Apple clang++ 21.0.0 -std=c++20 -fsyntax-only -Wall -Wextra` (including `<cctype>`).
     - `qft16_clifford_t.qasm`: Exact `BigInt` `Z[omega]` GridSynth (`eps = 1e-5`), `133` rotations (`34` unique angles) -> **`T = 6,757`**, `max_proj_dist = 9.852e-6`, `kmm_exact = true`, **`0` continuous `rx`/`ry`/`rz` gates** (Clifford+T-preserving ZX optimization), exact mod-8 `FeynmanPathSum` verified across raw-to-optimized Clifford+T (`pathsum_gates=17227->17205`, `17` segments), OpenQASM 3.0 validated.

## Reproduce

```bash
P=./target/release/phasec
D=demos/03_phase_quantum_studio

$P run "$D/01_surface_code_d23_qec.ph" --opt-level 3
$P run "$D/02_vqe_12q_20q_qlicm_studio.ph" --opt-level 3
$P run "$D/03_qft16_zx_gridsynth.ph" --opt-level 3

$P qasm "$D/03_qft16_zx_gridsynth.ph" --emit qasm  --opt --verify-equiv --validate --resources -o "$D/qft16_opt.qasm"
$P qasm "$D/03_qft16_zx_gridsynth.ph" --emit cudaq --opt --verify-equiv --validate --resources -o "$D/qft16_opt_cudaq.cpp"
$P qasm "$D/03_qft16_zx_gridsynth.ph" --emit qasm  --opt --clifford-t --synth-eps 1e-5 --verify-equiv --validate --resources -o "$D/qft16_clifford_t.qasm"
```
