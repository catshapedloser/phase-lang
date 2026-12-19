# Phase LLM Metal, CUDA & CPU-SIMD Verification Log (2026-12-19)

Hardware: Apple MacBook Pro M5 Pro (48 GB), macOS arm64.
Colab status: `0` active sessions, `4576.76` compute units remaining, `0.00/hr` usage rate.

## 1. Metal Shader Compilation (`xcrun -sdk macosx metal -c`)

- `runtime/phase_bitnet.metal`: `METAL_OK` (`2,198` lines, `25+` kernels including `gpu_bitnet_160_m5_linear_10r`, `gpu_bitnet_200_popcnt_linear`, `gpu_rope_update_kv`, `gpu_flashdecoding_splitk_gen`, `metal_tern160_m5_lm_head`).
- `runtime/phase_gpu_kernels.metal`: `METAL_OK`.
- `runtime/phase_metal.metal`: `METAL_OK`.

## 2. BitNet 1.58-bit CPU SIMD Verification & 5-Run Median Benchmarks (`ARM64 NEON`)

Command: `clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_bitnet.c runtime/test_phase_bitnet_cpu.c -o /tmp/t_bn -lm && /tmp/t_bn`

- Correctness: `20/20` unit/shape/edge tests PASS (`max_abs_err=0.000e+00`, `live_allocs=0`, `live_bytes=0`).
- `GEMV 2048x2048`: `ref=15.8294 ms (0.53 GOPS)` | `opt=0.1133 ms (74.06 GOPS)` | `139.74x` | `cksum=245fd52a03ae399c`
- `GEMV 4096x1024`: `ref=15.7380 ms (0.53 GOPS)` | `opt=0.1043 ms (80.45 GOPS)` | `150.93x` | `cksum=aed166a166679903`
- `GEMV 4096x4096`: `ref=64.2105 ms (0.52 GOPS)` | `opt=0.1936 ms (173.32 GOPS)` | `331.67x` | `cksum=010b7e84214fd0b1`
- `GEMM 2048x2048 B=8`: `ref=125.6270 ms (0.53 GOPS)` | `opt=0.8942 ms (75.04 GOPS)` | `140.48x` | `cksum=db69b4a65b90ce45`
- `GEMM 4096x1024 B=8`: `ref=125.6980 ms (0.53 GOPS)` | `opt=0.9307 ms (72.10 GOPS)` | `135.05x` | `cksum=d449d2bfc0a5bd4c`

## 3. Honest Proof Boundaries & Known Hardware Finding

- Compiling `runtime/phase_bitnet.c` with `-march=armv9-a+sme2` succeeded (`COMPILE_RC=0`) but hit `SIGILL` (`SME2_RC=132`) on this host invocation; default `ARM64 NEON` is safe and bit-exact (`0.000e+00`).
- Metal shaders passed offline compilation (`xcrun -sdk macosx metal -c`); live GPU dispatch timing and Colab CUDA A100/H100 runs were not executed in this turn.
- Next priority: Add runtime `sysctlbyname("hw.optional.arm.FEAT_SME2")` gating before SME2 dispatch, and run a short Colab A100 CUDA parity/timing check.
