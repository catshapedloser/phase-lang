# Phase v2 Flagship Demo 2 — Native 1.58-Bit BitNet Autoregressive LLM Engine

A complete, self-contained **1.58-bit (`t2`) & 1-bit (`b1`) BitNet LLM inference engine** written in clean, idiomatic Phase (`main.ph`) with **ZERO `extern "C"` declarations**, compiled natively by `phasec` on Apple M5 Pro.

## Capabilities Demonstrated

1. **Native `tensor<t2>[M, K]` & `tensor<b1>[M, K]` Linear Algebra (`@` + CPU SME2 + Metal 4 GPU)**:
   - Automatic `1.6000 bpw` M-axis 5-rows/byte (`M5-One16`) packing (**exact `20.0%` DRAM savings** vs `2.00 bpw`) and `1.0000 bpw` binary (`b1`) packing with RAII deterministic drop (`live_allocs = 0, live_bytes = 0`).
   - Hoisted-streaming ARMv9 SME2 `BMOPA`/`BMOPS` (4-tile `ZA0..ZA3`, zero per-tile `SMSTART`/`SMSTOP` thrash) vs scalar ref vs Metal 4 `1.60 bpw M5-One16` (`5r/SG` hybrid for `M <= 6144`, `10r/SG` for `M > 6144`): **`0.00e+00`** bit-for-bit exact across all shapes and native `@` operator.
2. **Race-Free Generalized FlashDecoding Split-K (`flash_gqa_decode`)**:
   - Metal 4 GPU Split-K + `tg_size == 32` reduce vs exact CPU GQA on `H=20, Hkv=5, HD=128, seq=513`: **`4.84e-08`** max diff, plus verified `head_dim = 512 > 256` rejection guard (`-3`).
3. **Real Deterministic Vocabulary Tokenizer + 64-Token Autoregressive Rollout (`V = 128,256`, `seq = 512 -> 576`)**:
   - Encodes real prompt words (`phase`, `silicon`, `ternary`, `metal4`), verifies `bX16` after explicit `NaN` poisoning (`2.44e-04`, 1 FP16 ULP), post-attention (`0.00e+00`), raw `max_x` (`4.77e-07`), `1.60 bpw` vs `2.00 bpw` logits across all `128,256` vocab rows (`0.00e+00`), `1.60 bpw` vs CPU FP64 ref logits across all `128,256` vocab rows (`0.00e+00`), arbitrary non-multiple-of-5 `p.v_offset = 37` chunked `lm_head` (`0.00e+00`), and all `4/4` kernel bounds/tg guards.
   - Free-running 64-token rollout with live growing KV-cache (`512 -> 576`): **`64/64`** exact `1.60 bpw == 2.00 bpw` token parity, **`64/64`** exact matched-KV `1.60 bpw == CPU FP64 ref` token parity (Neumaier compensated Metal RMSNorm/SwiGLU + `MTLMathModeSafe` `libSafe` split; `60/64` independent-KV TF due to a single 1-ULP FP32-vs-FP64 `rintf` `.5`-tie across `2,031,616` quantizations), plus live `FP16 V=128,256` `lm_head` decode.
4. **Live Apple M5 Pro Full-Scale Cold-DRAM Benchmarks (Release `-O3`, `2B-4T` & `7B`, `seq = 512` & `4096`)**:

| Config | Seq | Engine / `lm_head` | p50 Wall (ms) | p50 GPU (ms) | tok/s (Wall) | tok/s (GPU) | Eff. GB/s | Active DRAM | Compression vs FP16 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **BitNet-2B-4T (30L)** | 512 | **1.60 bpw M5-One16 + 1.60b tern** | **4.61** | **4.26** | **216.7** | **234.8** | 122.5 | **497.6 MB** | **9.32x** |
| BitNet-2B-4T (30L) | 512 | 2.00 bpw popcnt + 2.00b tern | 5.03 | 4.67 | 198.6 | 214.0 | 137.5 | 612.7 MB | 7.57x |
| BitNet-2B-4T (30L) | 512 | 1.60 bpw M5-One16 + FP16 lm_head | 6.71 | 6.36 | 149.1 | 157.3 | 175.0 | 1,061.3 MB | 4.37x |
| **BitNet-2B-4T (30L)** | 4096 | **1.60 bpw M5-One16 + 1.60b tern** | **5.89** | **5.53** | **169.7** | **181.0** | 144.3 | **760.1 MB** | **6.45x** |
| BitNet-2B-4T (30L) | 4096 | 2.00 bpw popcnt + 2.00b tern | 6.25 | 5.90 | 159.9 | 169.5 | 155.6 | 875.2 MB | 5.60x |
| BitNet-2B-4T (30L) | 4096 | 1.60 bpw M5-One16 + FP16 lm_head | 7.91 | 7.55 | 126.5 | 132.5 | 184.0 | 1,323.8 MB | 3.70x |
| **BitNet-7B (32L)** | 512 | **1.60 bpw M5-One16 + 1.60b tern** | **8.59** | **8.21** | **116.4** | **121.8** | 159.1 | **1,245.8 MB** | **9.54x** |
| BitNet-7B (32L) | 512 | 2.00 bpw popcnt + 2.00b tern | 8.88 | 8.51 | 112.7 | 117.6 | 190.0 | 1,541.3 MB | 7.71x |
| BitNet-7B (32L) | 512 | 1.60 bpw M5-One16 + FP16 lm_head | 11.97 | 11.59 | 83.6 | 86.3 | 194.3 | 2,147.6 MB | 5.53x |
| **BitNet-7B (32L)** | 4096 | **1.60 bpw M5-One16 + 1.60b tern** | **10.15** | **9.80** | **98.5** | **102.1** | 181.3 | **1,693.8 MB** | **7.28x** |
| BitNet-7B (32L) | 4096 | 2.00 bpw popcnt + 2.00b tern | 10.52 | 10.16 | 95.1 | 98.4 | 205.3 | 1,989.3 MB | 6.20x |
| BitNet-7B (32L) | 4096 | 1.60 bpw M5-One16 + FP16 lm_head | 13.53 | 13.18 | 73.9 | 75.9 | 206.5 | 2,595.6 MB | 4.75x |

### Honest KV-Cache Footprint & Wave 5 Near-Bent FWHT INT8 KV Note (`[V22-11]`)

- **SLC vs Cold DRAM for KV Cache**: Across all rows above, all `L` transformer layers and `lm_head` weights are distinct non-overlapping DRAM buffers totaling `~458 MB` (`2B-4T`) to `~2.15 GB` (`7B`), which exceed Apple M5 Pro's System Level Cache (`~48 MB` SLC) and stream from cold LPDDR/DRAM every token. However, at `seq = 512` on `BitNet-2B-4T` (`L = 30, Hkv = 5, HD = 128`), the active FP16 KV cache is `30 * 2 * 5 * 512 * 128 * 2 = 39.3 MB`, which is reused across the 11 timed decode steps and can partially reside in M5 Pro's ~48 MB SLC (making `seq = 512` KV reads warmer than a fresh cold KV ring, whereas `seq = 4096` FP16 KV is `314.6 MB` — well past SLC).
- **Wave 5 `bitnet_v11` Near-Bent Signed FWHT Per-Head `float`-INT8 KV (`mode = 5` / `bench_m5 lm_mode = 4`)**: Sprint V2.4H ports Wave 5's in-register Near-Bent Signed FWHT (`R = H_128 * D_bent`, guarded strictly on `head_dim == 128`) + per-head `float`-scale INT8 KV quantization + zero-overhead cold-trigger Safe-`ss` RMSNorm into `runtime/phase_bitnet.{h,c,m,metal}`. At `2B-4T seq = 2048` on Apple M5 Pro, `lm_mode = 4` reduces active memory from `610.1 MB` to `537.5 MB` (`-72.6 MB`, halving KV bytes from `256 B` to `132 B` per head-token) and speeds up decode from `98.9` to `104.9 tok/s` (`9.13 ms` GPU vs `9.68 ms`), while achieving `cos = 1.000000` (`max_err = 0.018`) vs FP32 CPU reference even under synthetic `50x` 4-channel massive outliers.

*Verification receipts: `phasec check` PASS, `phasec fmt --check` PASS, `phasec verify` VERIFIED (`14` elided bounds checks, `25` proven no-overflow ops), `phasec build --sanitize` (ASan + UBSan) CLEAN (`0` errors), ThreadSanitizer (`-fsanitize=thread`) CLEAN (`0` data races), deterministic allocation balance `live_allocs = 0, live_bytes = 0`.*

## Reproduce

```bash
target/release/phasec check demos/02_phase_bitnet_llm/main.ph
target/release/phasec fmt --check demos/02_phase_bitnet_llm/main.ph
target/release/phasec verify demos/02_phase_bitnet_llm/main.ph
target/release/phasec build --opt-level 3 demos/02_phase_bitnet_llm/main.ph -o /tmp/demo2_bitnet
/tmp/demo2_bitnet
```
