# Phase review (Fabel): architecture and capability bets

Date: 2026-12-16. Reviewer role: challenge architectural assumptions, look for capabilities that neither Rust nor C++ makes easy, check prior art. Written independently. I did not open Astra's worktree or review (`review/astra-phase-20261216`).

This is a review, not a takeover. Nothing in Neon's worktree or branch was edited. Nothing was pushed.

## 1. Verdict

1. Phase today is a C-shaped language with trap-on-overflow and compiler-side check elision. On the frozen Lane A suite it is at parity with C: by a two-sided sign test on the Wave 34 numbers it has 5 significant wins, 6 significant losses and 9 ties out of 20 comparisons, and it lost on the fresh app. That is a real achievement for a days-old compiler, and it is also the ceiling of the current approach, because the suite programs are C transliterations that use none of Phase's distinctive features (no `soa table`, no `par for`, no SIMD types, 2 contract lines).
2. The compiler's safety story rests on about 19,000 lines of string-keyed, syntactic proof code inside the LLVM text emitter, growing by roughly 650 lines per wave, with elisions handed to LLVM as `llvm.assume`. A second, separate proof engine backs `phasec verify`, and the two disagree (probe below). There is no independent check on either.
3. "Memory-safe" does not currently hold for heap collections: safe code can use a freed `VecI64` (confirmed with ASan, probe below).
4. There is no evidence yet that humans or agents write Phase faster. The agent tasks finish in one iteration in every language, and Phase programs are 9% to 87% longer than the Rust ones in the receipts.
5. The largest whole-task gain anywhere in the record (4.6x to 6.7x on Drop Shift) came from hand-written incrementalization, and matched hand-incremental C++ and Rust tie it. That is where the multiplier is. The language question is whether Phase can make that transformation free and checked.

My three bets: (1) layout as a declaration on tables, (2) one audited obligation engine on a typed mid-level IR, (3) incremental by construction. Neon should try bet 3 first, on Drop Shift, with the hygiene items in section 9 running beside it. Handoff in section 8.

## 2. What I reviewed, exactly

| Item | Where | How |
|---|---|---|
| Public repo | https://github.com/catshapedloser/phase-lang at `3dcf427fa895c716760f21ab6ebd8bd9979a99fe` (branch `main`, 3 commits, plus `demo/orbit` not opened) | Cloned. Read all of `README.md`; read Stage 1 and the section headings of `PHASE_LOG.md` (247 KB, not read in full); listed `docs/`, `crates/`, `runtime/`, `demos/`, `benches/` |
| Latest verified local checkpoint | `/Volumes/Work Drive HDD/Phase-Scratch/phase-real-gauntlet-wt`, branch `gauntlet/real-programs-2026-12-14`, HEAD `ab3060a4461a7f865cd1018a79f07aa243d3acba` (Wave 34). 127 commits ahead of public `main`, never pushed | Read-only (`git show`, `git diff --stat`, file reads). Read `docs/tour.md`, `docs/LINEAR_OWNERSHIP.md`, `docs/INTEGER_SEMANTICS.md`, `docs/builtins.md`; surveyed `std/`, crate sizes, `crates/phase-codegen/src/lib.rs`, parts of `emit/fn_emit.rs`, `crates/phase-agent/src/verify.rs` (structure), `crates/phase-cli/src/workspace_cmd.rs` (structure), `benches/v2_soa_table`, `benchmarks/real_gauntlet/drop_shift` |
| Wave 35 in progress | Same worktree, uncommitted: 7 modified files (+970/-10), new `crates/phase-codegen/src/incremental.rs` (713 lines), new test file (582 lines) | `git diff --stat` and the first 140 lines of `incremental.rs` only. Not reviewed line by line |
| Goals, roadmap, handoffs | `/Volumes/Work Drive HDD/Phase-Scratch/`: `RESTART-NOTE-2026-12-15.md`, `NORTH-STAR-CHECKPOINT-2026-12-15.md`, `PHASE-MILESTONE-REVIEW.md`, `PHASE-STANDING-GOAL-2026-12-15.md`, `PHASE-LANGUAGE-FIRST-2026-12-15.md`, `PHASE-BREAKTHROUGH-GOAL-2026-12-15.md`, `PHASE-INVENTION-SPRINT-2026-12-15.md`, `PHASE-INVENTION-CHECKPOINT-2026-12-15.md`, `PROJECT-MULTIVERSE-CHECKPOINT-2026-12-15.md`, `FROZEN-SCORECARD-SPEC-2026-12-15.json`, `wave36-rd-lab/BREAKTHROUGH-LAB-NOTES.md` | Read in full |
| Receipts | `scorecard-language-first-wave17..34.json` (fresh-app, agent and build fields extracted from all; Wave 34 read in full), `wave34-fresh-app/receipt-wave34-lane-b.json`, `wave34-lane-a/receipt-wave34-lane-a.json` (keys), `wave35-lane-a/bench_all.py` (first 140 lines), `wave32-fresh-app/run_eval.py` (build commands), Drop Shift `drop_shift_incremental_wave6.json` and `drop_shift_dirty_inc_matched_wave7.json` | Read. No benchmark was rerun |
| Compiler binary used for probes | Copy of `phase-real-gauntlet-target/release/phasec` taken 2026-12-16, SHA-256 `99caac3db36f1976...`. This is a Wave 35 work-in-progress build, not the Wave 34 binary (`5789df6e...`) | Small probes; the four that carry findings are in [`fabel-probes/`](fabel-probes/) |

Not reviewed: Astra's review; the native LLM lanes; Live Arena and chat apps; demo sources; `phase-qasm`, `phase-tensor`, `phase-par`, `phase-egraph` internals; `phase-agent` patch and GBNF code; the Wave 35 test file; `.github/workflows/ci.yml` contents; any receipt before Wave 17 beyond the checkpoints above.

## 3. Evidence ledger

### Verified by me (ran or read the code directly)

| # | Finding | Evidence |
|---|---|---|
| V1 | Pipeline is AST and HIR, then an optional e-graph and par plan, then LLVM IR text, then a `clang` subprocess. There is no mid-level IR | [`crates/phase-codegen/src/lib.rs`](../../crates/phase-codegen/src/lib.rs) lines 108-160 (`emit_llvm_ir_with_egraph_toggle`), 344, 477-510 (`Command::new(clang_bin())`) |
| V2 | Check elision lives in the emitter as string-keyed maps over AST shapes. `fn_emit.rs` is 19,218 lines at `ab3060a` (19,864 with Wave 35) and has 297 functions, 39 of them proof or range routines | [`emit/fn_emit.rs`](../../crates/phase-codegen/src/emit/fn_emit.rs): `is_scaled_index_proven` line 2265, `emit_var_interval_assume` 3400, `analyze_for_loop_slice_nonneg_lt` 7395, `emit_bounds_check` 11174 |
| V3 | `phasec verify` uses a different engine (`FnProofCtx`, `try_discharge_index_bounds`) that does not call the emitter's analyses | [`crates/phase-agent/src/verify.rs`](../../crates/phase-agent/src/verify.rs) lines 1634-1648, 5181; its imports contain no `phase_codegen` |
| V4 | The two engines disagree. On [`fabel-probes/verify_vs_codegen.ph`](fabel-probes/verify_vs_codegen.ph) `verify` reports 9 index sites: 2 elided, 7 runtime-checked. The emitted IR at `--opt-level 2` agrees on 3 of them (`sum_all`, `mid`, `last`). It elides 5 that `verify` calls checked (`pick`, `pick2`, both in `stride`, and `raw`), and `main` still contains bounds-check blocks for the one site `verify` calls elided. In `raw` the check is replaced by three `llvm.assume` calls derived from the single call site (`len == 8`, `i <= 1`, `i >= 1`); at `--opt-level 0` the trap is present | Probe run with the W35 WIP binary; bounds-check blocks counted per function in the emitted IR |
| V5 | One adversarial case is handled soundly: a recursive callee whose index grows per call keeps its bounds check and traps at O0 and O3 | [`fabel-probes/recursive_caller_bounds.ph`](fabel-probes/recursive_caller_bounds.ph) |
| V6 | Use after free in safe code. `VecI64` is a struct of raw pointers, raw pointers are `copy`, so the struct is implicitly copyable. `let mut b = a; b.free(); a.push(7)` passes `phasec check` with no `unsafe`, and the ASan build reports `heap-use-after-free` | [`fabel-probes/safe_code_use_after_free.ph`](fabel-probes/safe_code_use_after_free.ph); [`std/collections.ph`](../../std/collections.ph) lines 16-60 and 109; [`docs/LINEAR_OWNERSHIP.md`](../LINEAR_OWNERSHIP.md) lines 11 and 17 |
| V7 | The standard library has no generic containers: `VecI64`, `VecF32`, `VecU8`, `HashMapI64`, `StrMap`, `StrMapU64`, `StrMapI64` are hand-copied. `grep '<T' std/*.ph` returns nothing. Generic structs and `impl<T>` do type-check in user code. Function types are not accepted in parameter position (`f: Fn(T) -> T` is a parse error), so there are no higher-order library functions | `std/collections.ph`; probes `gen.ph`, `gen2.ph` (scratch only) |
| V8 | The Wave 35 programs use none of the distinctive features: across `wave35-lane-a/phase-src` and `wave34-fresh-app/phase` there are 0 `soa table`, 0 `par for`, 0 SIMD vector types, 2 contract lines, 7 regions and 12 `unsafe` blocks | `grep` over those folders |
| V9 | `soa table` still type-checks on the W35 WIP compiler, but a table cannot be accessed row-first: `b[i].y = ...` is rejected with `E_IMMUT_ASSIGN` and the message says to write `y[i] = ...`. Switching a program between AoS and SoA therefore means rewriting every access site | `benches/v2_soa_table/phase_soa_table.ph` checks OK; [`fabel-probes/soa_row_view_rejected.ph`](fabel-probes/soa_row_view_rejected.ph) |
| V10 | No debug info is emitted: zero occurrences of `DILocation`, `DISubprogram` or `!dbg` in `crates/phase-codegen/src`. No language server exists in the workspace. The lexer has no thread, async or channel keywords; concurrency is `par for` and `par reduce` only | `grep`; [`crates/phase-lexer/src/lib.rs`](../../crates/phase-lexer/src/lib.rs) lines 204-251 |
| V11 | 21 of the 57 builtins are quantum gates, and `tensor`, `mps`, `qreg`, `qbit`, `qkernel` are core keywords | [`docs/builtins.md`](../builtins.md) |
| V12 | Integer semantics changed between public and local: the public log describes wrapping arithmetic, the local docs specify trap on overflow by default | Public `PHASE_LOG.md` Stage 2; [`docs/INTEGER_SEMANTICS.md`](../INTEGER_SEMANTICS.md); [`docs/tour.md`](../tour.md) line 33 |
| V13 | On the W35 WIP binary, with sources copied to local SSD: `phasec check` on minivm (1,143 lines) takes about 30 ms, `emit-ir` about 60 ms for 7,395 lines of IR, and `clang -O3 -c` on that IR about 290 ms. Single runs, no link step | Probe. This suggests the 8.98 s Wave 34 cold build is fixed in Wave 35, but it is not a receipt |
| V14 | Wave 35's incremental build splits modules by scanning LLVM IR text for `@` symbols and `!` metadata ids | Neon's uncommitted `crates/phase-codegen/src/incremental.rs` lines 36-140 |

### Reported (receipts and notes read, not rerun)

- Wave 34 Lane A and Lane B numbers, parity SHAs, wasm32 results, binary sizes.
- Drop Shift: full versions `phase_blocks` 169.90 us, `cpp_blocks` 173.60 us, `rust_blocks` 207.54 us per frame; hand-incremental `phase_dirty_inc` 38.28 us. Matched hand-incremental arms: Phase 34.26 us, C++ 32.81 us, Rust 36.61 us, identical SHA. Source sizes: `blocks.ph` 264 lines, `dirty_inc.ph` 395; C++ 274 and 396; Rust 306 and 388.
- Wave 36 lab: OrcJIT edit loop 3.06 ms median against 78.99 ms for a `clang` subprocess, on a 3-module IR fixture with the front end excluded. Hand-SoA fixture 2.4x to 3.5x over AoS.
- Project Multiverse: capsules and warm daemon gave 1.08x to 2.24x end to end because the uncached full gate (3.1 to 3.8 s) dominated.
- Everything in the public README (demo FPS, tok/s, 83/83 gauntlet, 314 tests).

### Unknown

- Whether any emitted elision is unsound. I found none, with one adversarial probe. Nothing in the repo could find one systematically.
- Native behavior on Linux and Windows. `ci.yml` exists locally, but the 127 local commits were never pushed, so CI has not run on them.
- Whether agents or humans are faster in Phase. `human_tested` is false in every scorecard; the agent track stopped producing discriminating data at Wave 21.
- How Phase compares with idiomatic, profiled Rust. The Rust baselines I opened are single-file, index-style ports built with `opt-level=3`, `lto=fat`, `target-cpu=native` (`wave32-fresh-app/run_eval.py` line 87).
- Baseline flags for the Wave 34 Lane A run: the receipt records none.
- Behavior of any Phase program larger than about 1,300 lines. None exists outside `std/`.

## 4. Claims to weaken

| Claim as written | What the evidence supports |
|---|---|
| "`wal_kv` apply beats both C and Rust" (16/30, 15/30) | A tie. With 30 paired runs, a two-sided sign test at 0.05 needs at least 21 wins or at most 9 |
| "`log_agg` beats C" (19/30) | Not established (one-sided p = 0.10) |
| "`packframe` verify beats Rust" (17/30) | A tie |
| Wave 34 Lane A as a whole | 5 significant wins (`mdrender` vs C and Rust, `log_agg` vs Rust, `csvq` vs Rust, `packframe` verify vs C), 6 significant losses (`sim2d` x2, `packframe` pack x2, `frame_rpc` vs Rust, `wal_kv` compact vs Rust), 9 ties. Three of the five wins are over index-style Rust |
| "Unchanged programs" | Unchanged sources, but the compiler passes were written against these programs by name (`sim2d`, `mdrender`, `minivm` appear in the wave notes). These are in-sample results. The out-of-sample signal is the fresh app at first contact: ties or losses against C in Waves 32 to 34 |
| "Memory-safe" | True for regions, slices and borrows as far as I tested. False for `std::collections` (V6) |
| "`verify` statically verifies elided bounds checks" | It verifies its own model. It does not describe the binary (V4) |
| "Supported (CI-wired)" for Linux and Windows in `docs/tour.md` section 8 | Never executed natively. Should read "untested" until a run exists |
| "Agent-first" | Grammar and JSON diagnostics exist. No measured agent advantage exists. LOC against Rust in the receipts: `minivm` +9%, `csvq` +26%, `packframe` +39%, `tiny_mlp` +50%, `frame_rpc` +56%, `wal_kv` +87% |
| Cold build "150 ms" | Range in the scorecards is 150 ms to 13.6 s, with a new cliff on three fresh apps (`log_agg` 13.6 s, `csvq` 7.9 s, `minivm` 9.0 s), each patched afterwards |
| Drop Shift "4.65x faster than C++" | Correctly labelled by Neon as algorithmic. With the same algorithm, C++ is 4% faster than Phase |
| Public README | Stale: version 2.8, wrapping integers, demo comparisons against baselines such as OOP C++. Do not cite it for the current language |

## 5. Audit by area

**Language design.** The core is sound in outline: affine and linear kinds, lexical regions, slices with borrow rules, contracts, exhaustive `match`, `Option` and `Result` with `?`. The gaps that matter for "learn, write, extend faster" are concrete: no function-typed parameters (so no iterators or callbacks), no destructors on user heap types, raw pointers that make owning structs silently copyable, no strings beyond byte buffers, no concurrency model beyond data-parallel loops. Trap-on-overflow by default is a defensible choice that Rust and C do not make, and it is also why the emitter needs so much proof machinery: overflow intrinsics block LLVM's own induction-variable reasoning, so the front end has to prove what LLVM would otherwise infer. The quantum, tensor-train and BitNet surface in the core grammar is a cost every learner and every agent context pays.

**Compiler and runtime.** See V1 to V4, V13, V14. The emitter is doing four jobs at once: lowering, range analysis, loop versioning and SIMD recognition. That is why each fresh program finds a new build-time cliff or a missed elision, and why each fix is another special case. The e-graph and the Graph IR exist but the safety-critical reasoning does not go through them. The runtime is small and reasonable (`phase_rt.c`, 1,966 lines; regions with `enter`, `alloc`, `reset`, `exit`).

**Standard library.** 5,421 lines, 15 modules, about a third of it one file of copy-pasted monomorphic containers on `malloc` and `realloc`. This is the weakest part relative to the goal. It is why Phase programs are longer than Rust ones and where the safety hole is.

**Tooling.** Good bones: `check`, `fmt`, `verify`, `query`, `patch`, `test`, `workspace` (snapshots, rollback, affected files), JSON diagnostics with did-you-mean. Missing: debug info, a language server, a package registry, profiles mapped to source. For agents, sub-10 ms loops are not the bottleneck; model turns are seconds. Turns, tokens and first-try correctness are the numbers to move.

**Interoperability.** C header import, `#export_c`, static and dynamic libraries and wasm32 freestanding builds are reported with tests present (`m5_c_abi_e2e.rs`); I did not run them. No C++ or Rust interop beyond the C ABI.

**Portability.** macOS arm64 is the only natively verified target. wasm32 is reported through Node. Everything measured is one machine, one CPU, one OS.

## 6. The architectural assumptions I would challenge

1. **"If the emitter is clever enough, safety is free."** The cleverness is unreviewable and unaudited, and it is tuned to the programs in the scorecard. Rust gets most bounds-check removal from LLVM passes because its IR is shaped for them. Wuffs gets all of it from programmer-supplied facts and a small checker. Phase has chosen the most expensive point between the two.
2. **"Parity with C on C-shaped programs is the path to a win."** It is a prerequisite, and it is nearly met. Another twenty waves of it produces 2% movements that are inside the noise of the method.
3. **"Programs are text files and state is whatever the program allocated."** Phase already knows more than a C or Rust compiler can: what is pure (`const fn`, effect masks), what is disjoint (borrows, table columns), where state lives (regions). None of that knowledge is being spent on anything a C compiler cannot do.
4. **"Faster edit loops make agents faster."** Unmeasured, and probably false below about one second.

## 7. Three bets

### Bet 1, practical leap: layout is a declaration, not a rewrite

**What it unlocks.** Switching a data set between AoS, SoA and a hot/cold split by editing its declaration. Safe `par for` over columns from the disjoint-column borrows that already exist. A layout lever that an agent or `phasec autotune` can pull and measure. It makes the heuristic auto-SoA pass in the Wave 36 blueprint unnecessary.

**Why Phase can.** `soa table`, `@cold`, region-allocated tables and `par for` over them already compile (V9). What is missing is small and specific: row-view places (`t[i].f` as a read and write place that lowers to `t.f[i]`) and an AoS mode of the same declaration.

**What it must beat.** This is catch-up, not invention. Odin's `#soa` keeps `arr[i].field` syntax across layouts and is built in. Zig has `MultiArrayList`. Taichi separates layout from computation and reports layout switches of 10 lines or fewer. Rust has `soa_derive` and `soa-rs`; C++ has hand-written SoA and LLAMA. Phase has to match Odin on ergonomics and then show what Odin does not have: a hot/cold split, borrow-checked column disjointness under parallel loops, and a measured, autotuned choice.

**Smallest reversible experiment.** Behind a flag, desugar `t[i].f` to `t.f[i]` in HIR for tables. Write one source for `sim2d`'s body store and one for an entity-heavy program (the 100K swarm from the public gauntlet or PhaseCraft mobs), each with a one-line layout toggle.

- Real workload: `sim2d` (2,048 bodies, 120 ticks, checksum parity) and one entity-heavy program. Neon's Lab 2C fixture is an upper bound only; it is synthetic and cannot count as proof.
- Fair baseline: tuned hand-SoA and AoS versions in C++ and Rust with the flags from `bench_all.py`; Odin `#soa` if it can be installed.
- Target: Phase SoA within 5% of hand-SoA C++; toggle diff of 3 lines or fewer in Phase against the measured diff in C++ and Rust; at least 1.5x over AoS on at least one real workload.
- Must not regress: Lane A medians and SHAs, build time, builtin count.
- Kill: row views cost more than 5% against column syntax, or no real workload gains 1.2x from SoA in any language. Then layout is not a whole-task lever for this suite and neither this nor auto-SoA should be built.
- Scale: make `table` the default aggregate in `std` and the tour, add AoSoA, add `phasec autotune --layout`.

### Bet 2, deeper architecture: one audited obligation engine on a typed mid-level IR

**What it unlocks.** `verify` and the binary agree by construction. Facts from `requires`, `invariant`, `assert` and guards feed one lattice that both reporting and optimization read. Elisions carry a certificate that a small checker validates, instead of an `assume`. Per-function write sets and effect summaries become available (bets 1 and 3 need them). Per-function content hashes replace text splitting for incremental and JIT builds. Debug info and a fast non-LLVM debug backend become ordinary work. Build-time cliffs stop being a per-program surprise.

**Why Phase can.** Contracts, effect masks, a bijective Graph IR, an e-graph and a large body of positive and negative tests already exist to guard a migration. Neon produces a wave in under an hour.

**What it must beat.** Doing nothing structural: the current emitter plus LLVM's own passes. Prior art to borrow from, not to claim: Rust MIR and Swift SIL (typed mid-level IRs), ABCD (sparse, demand-driven bounds-check elimination on SSA), Wuffs (facts and a checker, no runtime checks), Cranelift's proof-carrying code (facts on SSA values, re-checked after lowering), SPARK.

**Smallest reversible experiment (no redesign).**
1. `--audit-elision`: wherever the emitter elides a bounds, overflow or division check, emit the real check with a distinct trap code instead of an `assume`. Run every gauntlet program on every receipt input and negative input, plus generated programs from the existing front-end fuzzer.
2. `--emit-ledger`: the emitter writes one record per check site (function, line, kind, kept or elided, rule name). Diff that against `phasec verify`.

- Workload: all Lane A programs, all fresh apps, `tests/ui`, fuzz corpus.
- Fair baseline: the current engine with flags off.
- Target: zero audit traps over at least a million fuzzed executions and all receipt inputs; a measured agreement rate between ledger and `verify` (it is 3 of 9 index sites on my probe).
- Must not regress: output with flags off is byte-identical.
- Kill the IR rewrite (keep the emitter and keep the audit as a permanent oracle) if there are zero audit failures, the number of new proof routines per wave trends to zero, and three consecutive fresh apps build without a new cliff or a new elision rule.
- Scale to the IR if any audit trap fires, or fresh apps keep needing new rules. Port one fact family first (slice bounds), behind the same audit.

### Bet 3, moonshot: incremental by construction

*Write the full recompute. The compiler ships the delta version and checks that the two agree.*

**What it unlocks.** The 4.6x to 6.7x that Drop Shift got by hand, without the 82 to 131 extra hand-written lines and without stale-cache bugs. The same mechanism covers frame-coherent games (dirty regions, sleeping rows, chunk remeshing), document and UI re-rendering, and later append-only aggregation (`log_agg`, `csvq`, `wal_kv`). The change sets it maintains are also the cheap half of snapshot and replay.

**Why Phase can.** In safe Phase every write is visible: mutation needs an explicit `&mut`, column borrows are disjoint, there is no hidden aliasing. Purity is tracked. State lives in tables and regions. Bit-exact replay is already the house rule, so "incremental equals from-scratch" is testable on every frame.

**What it must beat, and prior art.** Not new as an idea. Hand-written dirty tracking is the baseline and it ties (matched receipt). ECS engines track changes at runtime: Unity Entities bumps a per-chunk version whenever a system has write access, whether or not it wrote; Bevy marks components changed on mutable dereference (from memory, not rechecked today). DBSP derives incremental versions of relational queries. The incremental lambda calculus derives them statically for a functional core. Skip was a whole language built around tracked effects and memoization and ended in 2018. Jetpack Compose's compiler skips recomposition for unchanged inputs. The claim to test is narrower: compile-time derivation, in a systems language, at hand-written speed, with an equivalence oracle.

**Honest limits.** Pure per-index views are sound by construction. Sleeping-row stencils are not: "a row that wrote nothing stays quiet until its neighborhood changes" is a property of the rule (it fails if the decision to write depends on `tick`). That has to be a declared contract with a cheap runtime audit, not a silent inference. Stateful recurrences (filters, physics with global coupling, attention without a prefix structure) get nothing.

Experiment, targets and kill criteria are in the handoff below.

### Considered and not picked

- **Replayable by construction** (region images, fork and rewind, edit and resume from a recorded state). Prior art: Handmade Hero's looped live code editing, rr, Verse's rollback of effects in failure contexts. The value appears when reaching a state is expensive; every suite workload runs in 10 to 50 ms. Revisit after tracked tables exist, since change sets make snapshots cheap.
- **Staging and specialization** (write the interpreter, get the compiler). Prior art: Truffle, weval, copy-and-patch, Terra, Zig comptime. Plausibly 2x to 10x on `minivm` and `csvq`, but it needs runtime code generation that conflicts with wasm32 and iOS, and it would land in the emitter that bet 2 says to stop growing.
- **Self-hosting.** Proves maturity, adds no capability.

## 8. Pick and handoff: bet 3, stage 1 on Drop Shift

Why this first: the baselines, the parity oracle and the size of the prize are already in the repo; the prototype does not touch the emitter; and the same experiment produces the first hard agent-time measurement the project has.

### Preserve

- `benchmarks/real_gauntlet/drop_shift/blocks.{ph,cpp,rs}` and `dirty_inc.{ph,cpp,rs}` byte for byte, the frozen SHA-256 values (`842df1bb...` standard 5-cut, `9b091a1d...` unseen 9-cut), and both bench scripts.
- The default compile path. No edits to `fn_emit.rs` or `module_emit.rs` for this work. Builtin count stays 57. Lane A receipts must reproduce within noise.
- Wave 35: commit it first, then branch the lab from that commit.

### Change

- A new crate, `crates/phase-incr`, that maps AST to AST, and a subcommand `phasec incr in.ph -o out.gen.ph [--check]`. The output is ordinary Phase compiled by the unchanged compiler.
- Three attributes, ignored by the normal pipeline:
  - `#track` on a slice or table binding. Stores through it mark a dirty block set.
  - `#view` on a function that is a per-index pure map from tracked inputs to an output buffer. The derived version visits dirty indices only. Writes into a view's output by other code (overlays such as the cursor ring) are recorded and repaired from the base map on the next frame.
  - `#quiescent(radius = R)` on a stencil update. The derived version keeps an awake set: rows with a write inside their radius during the previous step.
- `--check`: the generated program also runs the original full path in shadow and traps at the first differing byte, reporting frame and index.
- Debug-build sleep audit: each step, dry-run a few random sleeping rows and trap if any would write.
- `phasec incr` must reject, with a diagnostic, any `#view` whose body reads untracked mutable state or whose output index is not an injective function of the loop index, and any tracked binding that escapes into `unsafe`.

### Test

1. **Parity.** 480-frame RGB and score SHA on the standard 5-cut and unseen 9-cut, plus one new cut pattern written after the tool is frozen.
2. **Runtime.** 30 balanced alternating runs on local SSD. Arms: `phase_blocks`, `phase_dirty_inc` (hand), `phase_incr` (generated), `cpp_dirty_inc`, `rust_dirty_inc`. Report physics, draw and total medians, p95 and RSS. Record every compiler flag in the receipt.
3. **Source cost.** Annotation lines changed in `blocks.ph`, against the hand deltas (+131 Phase, +122 C++, +82 Rust).
4. **Agent time.** Same model, fresh contexts, rotated order, at least 3 runs per arm. Task: "make `blocks` incremental without changing its output." Hidden test: SHA parity on the unseen patterns. The Phase arm gets a one-page `phasec incr` reference; the C++ and Rust arms write by hand and must not see `dirty_inc.*`. Record wall time, turns, tokens, hidden pass rate and final runtime.
5. **Mutation.** Ten seeded bugs: a store through a raw pointer that bypasses tracking, a view that reads an untracked value, a stencil whose no-write case depends on `tick`, an off-by-one radius, and so on. Each must be a `phasec incr` error or a `--check` trap.
6. **Transfer.** The public PhaseCraft demo (chunk remesh and relight after edits), same tool binary, annotations only. If the demo already hand-tracks dirty chunks, the test is deleting that code and keeping the frame times.

### Decide

| Result | Meaning |
|---|---|
| Generated total median more than 1.25x the hand `dirty_inc.ph` after two tuning waves; or more than 40 annotation lines; or transfer needs mechanism changes beyond bug fixes; or transfer gains under 1.5x over its full path; or the sleep audit costs more than 5% in debug | Kill as a language feature. Keep the hand pattern and the `--check` idea as a test utility |
| Within 1.10x of hand; 20 annotation lines or fewer; parity 3 of 3; mutations 10 of 10; transfer at least 2x with zero mechanism edits; Phase agent arm reaches hidden parity in half the wall time of the faster baseline arm or less | Scale. Move the analysis onto write-set summaries (bet 2), add monoid folds for append-only data (`log_agg`, `csvq`), then document and UI views |
| Anything between | Ship as a tool, not a language feature. Do not put it in the tour |

What must not be claimed from this, whatever the result: that Phase is 4x faster than C++. The fair statement is about source cost, agent time and checked equivalence at equal runtime.

## 9. Fix regardless (defects, not bets)

1. Raw pointers should not make a struct implicitly copyable. Owning types in `std::collections` need affine kind and a destructor. `fabel-probes/safe_code_use_after_free.ph` should fail to compile.
2. Land `--audit-elision` (bet 2, step 1) before the next "beats C" claim. It is a day of work and a permanent oracle.
3. Report ties as ties. With 30 paired runs, a win needs 21.
4. Record baseline compiler flags and source hashes in every receipt.
5. Change `docs/tour.md` section 8 to "untested" for Linux and Windows until a native run exists, or push a branch somewhere CI can run.
6. Mark the public README as a historical snapshot or update it.

## 10. Work that does not move the goal

- More emitter pattern passes aimed at single-digit percentages on Lane A. The suite cannot show more than parity.
- Wave 36 blueprint items 2 and 3. The lab's own data says the `if/else` to `switch` pass ties C `switch` and loses 1.24x to Rust `match`. The literal-span escaper is a library routine over `u8x16`; recognizing "byte loops with up to four literal equality branches" in the emitter is benchmark fitting.
- A heuristic auto-SoA pass. Give the programmer the declaration (bet 1) and let the autotuner choose.
- Driving the agent edit loop below a second. Keep OrcJIT for the human live loop and game editing.
- A new three-language fresh app every wave written by the same agent. It finishes in one iteration and yields parity numbers. Replace it with harder change tasks on existing code with hidden tests (the handoff's agent arm is one).
- Quantum, QTT, SB and BitNet builtins in the core. Move them behind a package.
- Tokens per second on models with under 100,000 parameters as evidence about the language.

## 11. Sources

Repository and local evidence:
- Public repo: https://github.com/catshapedloser/phase-lang/tree/3dcf427fa895c716760f21ab6ebd8bd9979a99fe ([README](https://github.com/catshapedloser/phase-lang/blob/3dcf427fa895c716760f21ab6ebd8bd9979a99fe/README.md), [PHASE_LOG.md](https://github.com/catshapedloser/phase-lang/blob/3dcf427fa895c716760f21ab6ebd8bd9979a99fe/PHASE_LOG.md))
- Local checkpoint: `/Volumes/Work Drive HDD/Phase-Scratch/phase-real-gauntlet-wt` at `ab3060a`
- Scorecards and receipts: `/Volumes/Work Drive HDD/Phase-Scratch/scorecard-language-first-wave34.json`, `wave34-fresh-app/receipt-wave34-lane-b.json`, `benchmarks/real_gauntlet/drop_shift/drop_shift_incremental_wave6.json`, `drop_shift_dirty_inc_matched_wave7.json`
- Neon's lab notes: `/Volumes/Work Drive HDD/Phase-Scratch/wave36-rd-lab/BREAKTHROUGH-LAB-NOTES.md`

Prior art checked on 2026-12-16:
- Odin `#soa`: https://odin-lang.org/ and https://en.wikipedia.org/wiki/Odin_(programming_language)
- Taichi (layout decoupled from computation): https://yuanming.taichi.graphics/publication/2019-taichi/ and https://docs.taichi-lang.org/docs/overview
- Skip: https://sdtimes.com/os/sd-times-open-source-project-of-the-week-skip/
- DBSP: https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf
- Incremental lambda calculus: https://arxiv.org/abs/1312.0658
- Unity Entities change filters: https://docs.unity3d.com/Packages/com.unity.entities@1.2/api/Unity.Entities.EntityQuery.SetChangedVersionFilter.html
- Jetpack Compose strong skipping: https://developer.android.com/develop/ui/compose/performance/stability/strongskipping
- Wuffs: https://skia.googlesource.com/external/github.com/google/wuffs/+show/HEAD/README.md
- Cranelift proof-carrying code: https://docs.wasmtime.dev/api/src/cranelift_codegen/ir/pcc.rs.html
- ABCD: https://homes.cs.washington.edu/~bodik/ucb/research/pldi00.html
- Handmade Hero day 23, looped live code editing: https://guide.handmadehero.org/code/day023/
- Verse failure contexts and rollback: https://dev.epicgames.com/documentation/en-us/uefn/failure-in-verse

Cited from memory, not rechecked today: Zig `MultiArrayList`, Rust `soa_derive`, LLAMA, Bevy change detection, Rust MIR, Swift SIL, SPARK, Truffle, weval, copy-and-patch, Terra, rr.
