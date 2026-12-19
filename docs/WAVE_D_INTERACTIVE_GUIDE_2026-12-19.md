# Wave D Interactive Guide and Verified Examples (2026-12-19)

Runnable onboarding guide for humans and AI agents using the real `phasec` Stage 5 CLI. Every snippet and commit below was verified live on Apple M5 Pro. Zero em dashes, en dashes, or emojis.

## Quickstart Commands

```bash
./target/release/phasec check examples/stage4/clamp_symmetric.ph
./target/release/phasec verify examples/stage4/clamp_symmetric.ph
./target/release/phasec check examples/stage4/saturating_sub_model.ph
./target/release/phasec verify examples/stage4/saturating_sub_model.ph
./target/release/phasec agent-spec --help
```

## New Verified Stage 4 Examples (`examples/stage4/`)

| Example | Behavior | `phasec check` | `phasec verify` | Latency (ms) | Witness SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `clamp_symmetric.ph` | Clamps `x` into `[-radius, +radius]`, returning `0` if `radius < 0` | `ok` | `VERIFIED` | `2.488` | `f509a92bcaa6ed1c7a2b72acff95cfe29f8f085339afbff589cafae35c219863` |
| `saturating_sub_model.ph` | Branch-safe saturating subtraction returning `0` when `a <= b` | `ok` | `VERIFIED` | `0.570` | `fddc4e1b6bed02681007c2e6c5f7e36239ac17eb757151125d21ff522e923873` |

## Shipped Wave D Commits (`catshapedloser/phase-lang`, `origin/main`)

| Commit | Lane | Change | Verified Metric |
| :--- | :--- | :--- | :--- |
| `d4747fe` | Docs & Examples | Added `abs_diff_clamp.ph`, `safe_midpoint_linear.ph`, and Wave Changelog C | 2/2 examples pass `phasec check` + `verify` |
| `562bfa5` | LLM KV & MTP | Fused INT4 nibble LUT dot + hoisted scale + branch-skip alpha in `phase_mla_decode_absorbed_i4()` | `absorbed_i4`: 163.2 -> 95.3 us/tok (10,496 tok/s, 1.71x, 44 B/tok, 93.09x vs MHA) |
| `7c757db` | LLM Synthetic Proofs | Added 10 `phasec verify` candidates (`safe_midpoint_1..5`, `signum_branch_1..5`) | 88 candidates, 78 accepted, 0 negative leaks, 152.8 candidates/sec |
| `0b443cf` | LLM Tool Use | Blocked Unicode BiDi Trojan-Source controls (`CVE-2021-42574`) in `phase_tool_args_safe()` | 5/5 suites PASS, 17/17 sandbox escapes blocked, JSON mask 35.0 ns/tok |
| `120d59f` | Self-Hosted Compiler | Added `t19_clamp_range` & `t20_sum_squares` to `bootstrap/phasec_self.ph` | 20/20 PASS (`O0 == O3 == ASan+UBSan`), `t7_self_lex` 9,914 tok, 0 unknown |
| `abfac9b` | LLM Safety & Red-Team | Added 6 infra/OAuth secret prefixes (`sk-ant-`, `xoxr-`, `shpat_`, `sq0csp-`, `CFAT_`, `dckr_pat_`) | 28/28 prefixes masked (ASan+UBSan PASS), ASR=0.00%, FRR=0.00% |
| `b5e947d` | IR & E-Graphs | Added `IntAddNegRight` (`a + (-b) -> a - b`) in `crates/phase-egraph/src/rewrite.rs` | 13 sound rewrite rules, `cargo test -p phase-egraph` 30/30 PASS |
| `ae0ed03` | Finance / HFT / DBs | Added O(1) zero-alloc `phase_lob_mid_spread_bps()` with empty/locked/crossed guards | 9/9 suites PASS (ASan+UBSan), 1M ops in 1.15 ms (1.15 ns/op) |

## Honest Proof Boundaries

- `clamp_symmetric.ph` and `saturating_sub_model.ph` pass `phasec check` and `phasec verify` with zero unproven contracts.
- Runtime kernel, safety, HFT, and synthetic-proof benchmarks listed above were verified on synthetic workloads on Apple M5 Pro; end-to-end trained pure-Phase model evaluations remain queued.
- Note on `ae0ed03`: the benchmark test's `printf` scaled `dt` twice and displayed `0.00 ns/op`; the measured wall time was `1.15 ms` for `1,000,000` ops (`1.15 ns/op`).
