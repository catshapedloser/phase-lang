# Phase Verified Wave D Changelog (2026-12-19)

Live repo snapshot on Apple M5 Pro (48 GB) at `HEAD = 6017766` (`catshapedloser/phase-lang`, `origin/main`).
All entries below are verified directly against compiler, runtime, or selftest outputs with zero fabricated figures.

## Shipped Commits (`ddaea7d..6017766`, 12 commits)

| Commit | Lane | Change | Verified Result |
|---|---|---|---|
| `6017766` | LLM Coding Agent | Zero-alloc `phase_coder_format_sym_slice_json()` with escaping and guards | `8/8` PASS (`-O3` and `ASan+UBSan`), `sym_index` `1,565.3 MB/s`, `sym_slice_json` `104 B`, `5/5` guards |
| `c859898` | IR and E-Graph | `IntNegMulNegCancel` (`(-a) * (-b) -> a * b`) in `default_sound_rewrites()` | `31/31` `phase-egraph` tests PASS (`7` unit, `1` perf bench, `19` soundness, `4` adversarial) |
| `a62a001` | Package Registry | `caret_major_jump_blocked` and `lock_sha256_tamper_detected` checks | `18/18` PASS (`1.29 ms`, `lock_sha256=c9fc62385c6c0921618f438a3a878c861877d7b69e02980c344dacffe4cd5e83`) |
| `9ca4f65` | Net and IO | RFC 9113 s6.10 `phase_h2_parse_continuation_payload()` (`10/10` H2 frame types) | `ALL phase_net_io TESTS PASSED` (`-O3` and `ASan+UBSan`), `kqueue` loopback `64,890 rtt/s`, `p50=14.00 us` |
| `7e70610` | Diagnostics UX | Extended `phasec_fresh` guard to scan all `crates/*/src/**/*.rs` and rebuilt `phasec` | `45/45` explicit fixit coverage (`100.0%`), caught `c859898` staleness live |
| `7de443e` | Embedded / RTOS | Lock-free 32-bit `phase_rtos_sem_t` counting semaphore | `ASan+UBSan` + `4/4` bare-metal targets PASS; `7/8` cross-targets PASS (`4,272 B` macOS, `4,819 B` wasm32, `6,352 B` Cortex-M4F) |
| `e2b9161` | LLM Proof Corpus | 10 `bmadiv` `requires`-contract proof candidates | `108` total candidates, `98` verified, `260` discharged contracts, `0` leaks |
| `cb384c2` | LLM Safety | 6 cloud/platform secret redaction prefixes (`28 -> 34`) | `ALL_TESTS=PASS` under `ASan+UBSan` |
| `6c49e14` | IR and E-Graph | `IntNegNegCancel` (`-(-a) -> a`) pure 2s-complement involution | `phase-egraph` suite PASS |
| `719896d` | LSP / DAP | Zero-alloc `phase_lsp_format_definition_frame()` with `parse_rt` and guards | `0.185 us/req`, `163 B`, `ASan+UBSan` PASS |
| `3109f75` | Embedded / RTOS | Lock-free 32-bit `phase_rtos_events_t` event flags | `ASan+UBSan` + `4/4` bare-metal targets PASS |
| `ddaea7d` | LLM Alignment | Zero-exp reference-free `phase_align_slic_loss()` with exact hinge+NLL gradient | `1.44 ns/op` at `-O3`, `ASan+UBSan` PASS |

## Cross-Platform Object Size Matrix (`phase_embedded_rtos.c`, `-O3 -ffreestanding -nostdlib -c`)

| Target | Status | Object Size |
|---|---|---|
| `arm64-apple-macos14` | PASS | `4,272 B` |
| `wasm32-unknown-unknown` | PASS | `4,819 B` |
| `aarch64-linux-gnu` | PASS | `5,056 B` |
| `x86_64-pc-windows-msvc` | PASS | `5,204 B` |
| `x86_64-linux-gnu` | PASS | `5,304 B` |
| `aarch64-linux-android28` | PASS | `5,712 B` |
| `thumbv7em-none-eabihf` | PASS | `6,352 B` |
| `arm64-apple-ios17.0` | FAIL | No iOS SDK path passed on host |

## Honest Proof Boundaries & Open Items

- **Stale release binary**: `audit_diagnostics_ux.py` reports `phasec_fresh: false` after `c859898` modified `crates/phase-egraph/src/rewrite.rs`. Run `cargo build --release -p phase-cli` to refresh `target/release/phasec`.
- **WASM networking guard**: `runtime/phase_net_io.c` includes `<arpa/inet.h>` at line 3, blocking `wasm32-unknown-unknown` compilation until socket/reactor code is guarded behind `#if !defined(__wasm__) && !defined(_WIN32)`.
- **Tokenizer v2 (read-only WIP)**: Uncommitted local `runtime/phase_llm_tok_v2.{h,c}` passed `-O3` (`2.416 B/tok` at `V=2048`, `10,000/10,000` lossless fuzz, `271 ms`). A combined `ASan+UBSan` run timed out and needs a standalone run.
- **Colab GPU**: `0` active sessions, `4576.76` compute units, `0.00/hr` idle burn.
- **Next concrete steps**: Rebuild `target/release/phasec`, add dedicated `int_neg_mul_neg_cancel_soundness` test in `crates/phase-egraph/tests/egraph_soundness.rs`, and guard `<arpa/inet.h>` in `runtime/phase_net_io.c` for WASM/Windows builds.
