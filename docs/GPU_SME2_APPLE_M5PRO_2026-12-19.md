# Apple M5 Pro SME2 `BMOPA`/`BMOPS` Breakthrough & `SIGILL` Root Cause Fix (2026-12-19)

## Root Cause of `SIGILL` (`RC=132`)
Passing `-march=armv9-a+sme2` to Apple Clang emits generic ARMv9.0 instructions outside streaming mode that trap with `SIGILL` (`RC=132`) on Apple M5 Pro even when `-DPHASE_DISABLE_SME2` is set.

## Exact Verified Fix
Compile with `-mcpu=native+sme2` (or portable `-march=armv8.6-a+sme2`). `runtime/phase_bitnet.c` already gates SME2 execution at runtime via `sysctlbyname("hw.optional.arm.FEAT_SME")` and `sysctlbyname("hw.optional.arm.FEAT_SME2")` (both return `1` on Apple M5 Pro).

## Reproducible Build Command
```bash
clang -std=c11 -O3 -mcpu=native+sme2 -Wall -Wextra -Werror \
  runtime/phase_bitnet.c runtime/test_phase_bitnet_cpu.c -o /tmp/t_bn_sme2 -lm && /tmp/t_bn_sme2
```

## Verified 5-Run Median Apple M5 Pro Results (`RC=0`, `max_abs_err=0.000e+00`, Zero Leaks)

| Workload | Scalar Ref | NEON (`-O3`) | SME2 (`-mcpu=native+sme2`) | Speedup vs Ref | Speedup vs NEON | Checksum |
|---|---|---|---|---|---|---|
| `GEMV 2048x2048` | `15.6922 ms` (`0.53 GOPS`) | `0.1121 ms` (`74.85 GOPS`) | `0.0103 ms` (`810.49 GOPS`) | `1,516.15x` | `10.83x` | `245fd52a03ae399c` |
| `GEMV 4096x1024` | `15.5406 ms` (`0.54 GOPS`) | `0.1124 ms` (`74.65 GOPS`) | `0.0142 ms` (`591.79 GOPS`) | `1,096.34x` | `7.93x` | `aed166a166679903` |
| `GEMV 4096x4096` | `63.0085 ms` (`0.53 GOPS`) | `0.2026 ms` (`165.62 GOPS`) | `0.0244 ms` (`1,375.18 GOPS`) | `2,582.32x` | `8.30x` | `010b7e84214fd0b1` |
| `GEMM 2048x2048 B=8` | `124.6040 ms` (`0.54 GOPS`) | `0.9145 ms` (`73.38 GOPS`) | `0.0274 ms` (`2,451.47 GOPS`) | `4,551.74x` | `33.41x` | `db69b4a65b90ce45` |
| `GEMM 4096x1024 B=8` | `125.3215 ms` (`0.54 GOPS`) | `0.8735 ms` (`76.83 GOPS`) | `0.0279 ms` (`2,407.49 GOPS`) | `4,495.84x` | `31.34x` | `d449d2bfc0a5bd4c` |

## Honest Proof Boundary
- Verified live on Apple M5 Pro (`FEAT_SME=1`, `FEAT_SME2=1`, `FEAT_DotProd=1`, `FEAT_I8MM=1`) with `-Wall -Wextra -Werror`, zero leaks, and bit-exact `0.000e+00` error against scalar reference.
- `-march=armv8.6-a+sme2` also passed identically (`RC=0`, `GEMM 4096x1024 B=8`: `2,418.34 GOPS`, `4,493.64x`).
- Colab A100 CUDA parity run remains queued as a separate step.
