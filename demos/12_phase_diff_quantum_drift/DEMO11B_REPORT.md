# Demo 12: Differentiable 3D Pacejka Physics & O(1) Region-Snapshot Quantum Timeline MCTS

**100% Pure Native Phase (`.ph`, ZERO `extern "C"`, ZERO per-step heap allocations) + Standalone Apple M5 Pro Objective-C/Metal PBR Viewer**

---

## 1. Manual Reverse-Mode Backprop Through 200-Step 3D Pacejka Drift Physics (`backward_pacejka_200`)

`phase_diff_pacejka.ph` unrolls `200` coupled 3D Pacejka drift steps (`dt = 0.016s`) in `forward_pacejka_200` and computes exact analytic gradients via hand-written reverse-mode backpropagation (`backward_pacejka_200`), including:
- Front & rear tire slip angles ($\alpha_f, \alpha_r$),
- 3D longitudinal pitch & lateral roll weight transfer ($F_{z,f}, F_{z,r}$),
- Pacejka Magic-Formula lateral forces ($F_y = D \sin(C \arctan(B \alpha))$),
- Counter-steer + yaw-rate damping control law parameterized by 6 trainable weights $\theta_{0..5}$.

### Central Finite-Difference Verification ($\epsilon = 10^{-6}$, `< 1e-6` Gate)

| Parameter | Analytic Gradient | Central FD Gradient | Relative Error |
|---|---:|---:|---:|
| `theta[0]` (`B_lat`) | `-0.023224245` | `-0.023224247` | `6.252e-08` |
| `theta[1]` (`C_lat`) | `-0.116693660` | `-0.116693660` | `1.963e-10` |
| `theta[2]` (`k_wt`) | `-0.037997868` | `-0.037997869` | `2.620e-08` |
| `theta[3]` (`k_cs`) | `+0.014569338` | `+0.014569337` | `1.086e-07` |
| `theta[4]` (`k_damp`) | `+0.026382316` | `+0.026382313` | `1.035e-07` |
| `theta[5]` (`k_thr`) | `-1.271007562` | `-1.271007562` | `2.508e-12` |
| **Max Relative Error** | — | — | **`1.086e-07` PASS** |

### Pure-Phase AdamW Optimization (80 Steps)

- **Wall-clock time**: **`0.906 ms`** (`11.3 us/step` for full 200-step `forward_pacejka_200` + 200-step `backward_pacejka_200` + AdamW)
- **Trajectory Loss**: **`0.9145 -> 0.7563`** (`-17.3%`)
- **Apex Drift Score**: **`1.0407 -> 1.0540`** (`+1.3%`)

---

## 2. `O(1)` Contiguous `region` Snapshot-Ring Quantum-Branching Timeline MCTS

Using a contiguous `region`-allocated snapshot ring (`alloc<f64>(160)` inside `region qd`), `phase_diff_pacejka.ph` forks **16 parallel future timelines** at the hairpin anchor (`40` steps each = `640` future states) with `O(1)` deterministic state rewind between branches and **0 per-step heap allocations**:

- **Wall-clock time**: **`23.0 us`** for all 16 timelines (`640` future states)
- **Top 4 Collapsed Quantum Timelines**:
  - Rank 1: `timeline[2]` — `score = 67.36`, `end = (31.44, 9.43)`
  - Rank 2: `timeline[1]` — `score = 66.38`, `end = (31.33, 9.43)`
  - Rank 3: `timeline[3]` — `score = 65.15`, `end = (31.56, 9.46)`
  - Rank 4: `timeline[0]` — `score = 63.48`, `end = (31.22, 9.43)`

### Standalone Objective-C/Metal PBR Viewer
- Rendered at `1280x720` via the standalone Objective-C/Metal viewer `demos/12_phase_diff_quantum_drift/metal/phase_gfx_quantum.m` + `phasedrift_quantum.metal` (`18.351 ms`, **`54.5 FPS`** on Apple M5 Pro Metal GPU):
  - `renders/quantum_timelines_hero.png`: 4 translucent Quantum Superposition Future Trajectory ribbons fanning ahead of the drift car toward the Quantum Ghost Twin.

---

## 3. Verification & Resource Receipts

- `phasec fmt --check phase_diff_pacejka.ph`: **PASS**
- `phasec check phase_diff_pacejka.ph`: **PASS**
- `phasec build --opt-level 3`: **PASS**
- `phasec build --sanitize` (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`): **PASS (0 ASan/UBSan errors; LSan disabled via detect_leaks=0)**
- `TSan` (`TSAN_OPTIONS=symbolize=0:halt_on_error=1`): **PASS (0 data races)**
- Peak RSS (`/usr/bin/time -l`): **`1,998,848 bytes` (`1.91 MiB`)** (`< 128 MiB` gate)
