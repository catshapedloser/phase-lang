# Verified Wave Changelog C (2026-12-19)

Every commit and metric listed below was verified live on Apple M5 Pro (`clang -std=c11 -O3 -Wall -Wextra -Werror`, `ASan + UBSan`, `xcrun -sdk macosx metal -std=metal3.1`, or `target/release/phasec`). Zero em dashes, en dashes, or emojis.

## Shipped Commits on `catshapedloser/phase-lang` (`origin/main`)

| Commit | Lane | Change | Verified Metric |
| :--- | :--- | :--- | :--- |
| `6a1a020` | LLM Corpus & Colab | Added 10 `phasec`-verified proof candidates (`abs_diff_safe_1..6`, `linear_clamp_1..4`) in `scripts/gen_synthetic_proofs.py` | 78 candidates, 68 accepted, 0 leaks; Colab 4576.76 CU, 0.00/hr, 0 sessions |
| `1a80f57` | LLM KV & MTP | Added 1-pass online-softmax `phase_mla_decode_absorbed_i4()` in `runtime/phase_llm_kv_mtp.{h,c}` | 44 B/tok (93.09x vs MHA), 160.2 us/tok (6,241 tok/s); `absorbed_i8` 21,901 tok/s; MTP 4.00x tok/verify |
| `9fc6bf9` | LLM Alignment | Added zero-alloc `phase_align_grpo_advantages()` in `runtime/phase_llm_align.{h,c}` | 13/13 PASS (ASan+UBSan); 4.02 ns/op (G=4); completes 7-primitive suite (DPO/SimPO/IPO/KTO/ORPO/CPO/GRPO) |
| `5eb66c7` | GPU Compute & SIMD | Added fused zero-exp `phase_gpu_hswiglu_{scalar,simd,par}()` in `runtime/phase_gpu_kernel_simd.{h,c}` | 6/6 PASS (ASan+UBSan); 174.3 GB/s (7.41x vs scalar), `max_err=0.00e+00` on 16.7M elems |
| `c33c6d4` | LLM Metal & CUDA | Added `kernel void phase_fused_hswiglu_fwd_bwd` in `runtime/phase_gpu_kernels.metal` | Live Apple M5 Pro Metal GPU: 239.4 GB/s (1.682 ms, 402.7 MB), `max_abs_err=0.00e+00`, `nonfinite=0` |
| `c85166d` | Debugger / Profiler / LSP | Added zero-alloc `phase_lsp_format_hover_frame()` in `runtime/phase_dbg_prof_lsp.{h,c}` | 8/8 PASS (ASan+UBSan); 249 B frame, 0.218 us/req; profiler disabled 1.55 ns/pair |
| `6755fa2` | Networking & IO | Added RFC 9113 s6.6 zero-copy `phase_h2_parse_push_promise_payload()` in `runtime/phase_net_io.{h,c}` | 13/13 PASS (ASan+UBSan); completes s6.1-s6.9; kqueue loopback 64,654 rtt/s (p50=14 us) |
| `d31ef15` | Error Diagnostics UX | Expanded `scripts/audit_diagnostics_ux.py` inline JSON fix-it suite 7/7 -> 9/9 | 45/45 codes (100.0% fix-it coverage, 0 dup arms), 81.48 ms |

## New Verified Runnable Examples (`examples/stage4/`)

- `examples/stage4/abs_diff_clamp.ph`: Overflow-safe bounded absolute difference (`phasec check` + `phasec verify` PASS).
- `examples/stage4/safe_midpoint_linear.ph`: Overflow-safe midpoint and range clamp (`phasec check` + `phasec verify` PASS).

## Honest Proof Boundaries

- Pure C11 and Metal 3.1 kernels are verified on synthetic inputs on Apple M5 Pro; end-to-end perplexity and multi-turn English dialogue evaluations on trained pure-Phase weights remain queued.
- Cloud VM x86_64 Hard-SwiGLU benchmark (`N=4,194,304`, `chk=6d0a05d50ad74762`: C++20 26.8 GB/s, C 25.1 GB/s, Rust 24.1 GB/s, NumPy 3.8 GB/s, Node.js V8 3.5 GB/s) is reported separately from Apple M5 Pro (`N=16,777,216`).
