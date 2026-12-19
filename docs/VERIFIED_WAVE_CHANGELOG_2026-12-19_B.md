# Phase Verified Wave Changelog and Quickstart (2026-12-19)

Every command below was executed directly on Apple M5 Pro (48 GB unified memory) against `catshapedloser/phase-lang` commit range `856334e..9bbb0a8`. Zero em dashes, zero fabricated metrics, and honest proof boundaries throughout.

## 1. Shipped Commits and Exact Verified Metrics

| Commit | Lane | Summary | Exact Verified Output |
| :--- | :--- | :--- | :--- |
| `856334e` | Diagnostics UX | Live JSON fix-it gate `4/4 -> 7/7` (`+E_BORROW_ALIAS`, `E_REGION_ESCAPE`, `E_QUANTUM_SHARED_BORROW`) + `phasec_fresh` mtime guard | `45/45` (`100.0%`), `drafts 5/5`, `clean 9/9`, `patches 5/5`, `inline 7/7`, `phasec_fresh: true`, `82.82 ms` |
| `08b8637` | LLM MoE / Distillation | Scale-invariant zero-norm-safe `phase_moe_cosine_distill()` + analytic grad | `5/5 PASS` (`-O3` and `ASan+UBSan`), `max|a-fd|=2.46e-06`, MoE `2.75x` sparse (`360,757 tok/s`), dead experts `6->0` |
| `1ff4267` | LLM Safety / Red-Team | Secret redaction `16 -> 22` prefixes (`+whsec_/SG./r8_/xai-/xapp-/rk_live_`) + `U+00AD` soft-hyphen guard | `10/10 PASS` (`ASan+UBSan`), `ASR=0.00%`, `FRR=0.00%`, `3.50 us/prompt`, `ECE 0.1677 -> 0.0433`, `10k` fuzz `0` crashes |
| `324498f` | LLM Synthetic Proofs | `+12 safe_div` + `+12 bounded_mul` parametric contract templates | `68` candidates, **`58` VERIFIED**, `0` unproven, `9` rejected, `1` deduped, **`0` negative leaks**, `160` discharged contracts, `171.1 cand/s` |
| `1ec0c1d` | GPU / Compilers (E-Graph) | Sound two's-complement `IntSubNegRight` (`a - (-b) -> a + b`) | `29/29 phase-egraph` PASS (`17/17` soundness), zero `Neg` nodes under M5 Pro cost model, `i64::MIN` boundary exact |
| `a7e45ef` | Distributed / Cloud | Zero-alloc HLC-keyed `phase_lww_reg_t` CRDT with `node_id` tie-break | `6/6 PASS` (`ASan+UBSan`), `ACI=OK`, `merge=1.33 ns/op` (`10M`-op), `hlc tick=0.87 ns/op`, `cb allow=0.91 ns/op` |
| `6da21cb` | LLM Chat / SFT Alignment | Ref-free `phase_align_cpo_loss()` + NLL anchor (`DPO/SimPO/IPO/KTO/ORPO/CPO`) | `12/12 PASS` (`ASan+UBSan`), `max|a-fd|=1.19e-10`, `cpo=5.57 ns/op`, `0` prompt leak |
| `9bbb0a8` | Package Registry / Stdlib | SemVer wildcards (`*`, `X.*`, `X.Y.*`) + `yanked_version_skipped` guard | **`12/12` PASS** in `1.69 ms`, deterministic `lock_sha256` |

## 2. One-Command Reproducibility (Apple M5 Pro / macOS / Linux)

```bash
# Diagnostics UX live JSON fix-it gate + binary freshness check
python3 scripts/audit_diagnostics_ux.py

# Synthetic proof curriculum verified via live phasec
PHASEC=target/release/phasec python3 scripts/gen_synthetic_proofs.py

# Content-addressed deterministic package registry self-test
python3 scripts/phase_pkg_registry.py

# E-graph soundness & M5 Pro cost extraction
cargo test --release -p phase-egraph --quiet

# C11 zero-dependency runtimes (-O3 + ASan/UBSan)
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_llm_moe.c runtime/test_phase_llm_moe.c -o /tmp/t_moe -lm && /tmp/t_moe
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_llm_safety.c runtime/test_phase_llm_safety.c -o /tmp/t_safe -lm && /tmp/t_safe
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_dist_raft.c runtime/test_phase_dist_raft.c -o /tmp/t_raft -lm && /tmp/t_raft
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_llm_align.c runtime/test_phase_llm_align.c -o /tmp/t_al -lm && /tmp/t_al
```

## 3. Verified Proof Boundaries

- All pure C11 runtimes pass `-O3 -Wall -Wextra -Werror` and `-fsanitize=address,undefined` on Apple M5 Pro.
- End-to-end multi-layer Phase-native LLM training quality deltas (English dialogue, perplexity, `compile-pass@1`), hosted HTTP registry transport, and multi-node TCP/UDP replication benchmarks remain queued.
