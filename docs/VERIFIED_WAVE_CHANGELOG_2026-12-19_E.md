# Phase Verified Wave E Changelog (2026-12-19)

Commits `37144a9..63f42a1` on `catshapedloser/phase-lang` (`origin/main`), verified on Apple M5 Pro (`48 GB` unified memory).

## Shipped Commits

| Commit | Area | Summary | Key Verified Result |
| --- | --- | --- | --- |
| `37144a9` | Diagnostics UX | Expand inline JSON fix-it regression suite (`+E_UNBOUND_VAR`, `+bool->i64`) | `inline_json_fixit_pass=11/11`, `45/45` codes (`100.0%`) |
| `9b08289` | LSP / DAP / Prof | Add zero-alloc `phase_lsp_format_document_symbol_frame()` | `frame=253 B`, `guards=4/4`, `ASan+UBSan PASS` |
| `da57e32` | LSP UX | Add `lsp_json_escape_str()` hardening for quotes, backslashes, control bytes | `frame=253 B`, escape + 220-quote overflow `PASS` |
| `90dff7f` | Cross Targets | Add FreeBSD ARM64/x86_64 and WASM64 freestanding targets | `CROSS_TARGETS=23/23_PASS`, `WASM32=840 B` (`macOS==NodeV8==BunJSC`) |
| `15b7ac4` | Synthetic Proofs | Add 10 `bmuldiv_{1..10}` `requires`-contract proof candidates | `118/128` verified, `380` discharged contracts, `0` leaks |
| `f04a7a3` | Phase LLM MoE | Add overflow-safe `phase_moe_logcosh_distill()` with exact `tanh` gradient | `max_fd_err=3.52e-06`, BitNet MoE `2.69x` speedup (`350,662 tok/s`) |
| `aac5e1b` | Networking / IO | Add constant-time RFC 9113 s3.4 `phase_h2_validate_connection_preface()` | `ALL phase_net_io TESTS PASSED` (`ASan+UBSan PASS`) |
| `15ebc31` | Security / Proofs | Add `phase_sub_u64_checked()` and branchless `phase_ct_is_zero_bytes()` | `10/10 OK`, Poly1305 `2,063.7 MiB/s`, ChaCha20 `1,378.2 MiB/s` |
| `429f478` | HIR Soundness | Reject concrete non-`Bool` `if` conditions with `E_TYPE_MISMATCH` | `inline_json_fixit_pass=12/12`, `proofs=118/118`, `phasec_fresh=true` |
| `63f42a1` | Distributed / Cloud | Add zero-alloc fixed-replica `PN-Counter` CRDT (`PHASE_PN_MAX_NODES=8`) | `7/7 PASS`, `ACI=OK`, `guards=5/5`, `ASan+UBSan PASS` |

## One-Command Reproduction

```bash
python3 scripts/audit_diagnostics_ux.py
python3 scripts/gen_synthetic_proofs.py /tmp/synth_proofs.jsonl
bash scripts/verify_cross_targets.sh
target/release/phasec verify examples/stage4/bmuldiv_contract_demo.ph
```

## Runnable Example Added

- `examples/stage4/bmuldiv_contract_demo.ph`: Demonstrates bounded multiply-then-divide `requires` contracts paired with an explicit `Bool` comparison (`if q != 400`) verified by both `phasec check` and `phasec verify`.

## Honest Proof Boundaries

- Live-executed cross-target checksum parity (`0x332801d55ffce865`) covers `macOS ARM64`, `WASM32` (Node.js V8), and `WASM32` (Bun JSC). The other 20 targets in `scripts/verify_cross_targets.sh` are compile/archive-verified only on Apple M5 Pro.
- C11 runtime primitives (`phase_dbg_prof_lsp`, `phase_llm_moe`, `phase_net_io`, `phase_sec_crypto`, `phase_dist_raft`) are verified under `-O3 -Wall -Wextra -Werror` and `ASan+UBSan` on Apple M5 Pro. Multi-host cluster tests, formal dudect/ct-verif timing proofs, and full-model GPU training ablations remain queued.
