# Phase Autonomous Agent & Universal RE Workflow Skill (`phasec`)

Use `phasec` as a first-class, machine-verifiable compiler, reverse-engineering lifter, cross-language migrator, and proof-checked self-evolving language toolchain.

## 1. Daily-Driver & Structured Inspection Loop
- **Scaffold a project**:
  `phasec new <project_name>` -> creates `Phase.toml`, `src/main.ph`, `tests/basic.ph`.
- **Discover & run tests**:
  `phasec test [path]` -> discovers `#test` and `test_*` functions, compiles natively, and reports per-test pass/fail timings.
- **Structured diagnostics**:
  `phasec check <file.ph> --format json` -> emits deterministic JSON diagnostics (`code`, `severity`, `span`, `node_id`, `suggested_fix`).
- **Preorder NodeId inspection**:
  `phasec query <file.ph> --format json [--node <id>]` -> inspects unified AST/HIR preorder `NodeId`s, types, attributes, and contracts.
- **Canonical formatting**:
  `phasec fmt <file.ph> --write` / `--check` -> idempotent AST & Graph-IR-preserving formatting.
- **CRC-32C binary AST/HIR patching**:
  `phasec patch <file.ph> --patch <ops.json|patch.phpt> [-o out.ph] [--emit-phpt out.phpt]`
- **Contract & witness_v6 verification**:
  `phasec verify <file.ph> --format json` -> proves contracts, statically elided bounds checks, and SHA-256 receipts.
- **PGO Contextual LinTS autotuning**:
  `phasec autotune <file.ph> --iters 6 --runs 5 [-o best.ph] [--report report.json] [--no-fast-math]`

## 2. Constrained Decoding & Machine Spec (`agent-spec`)
- **Emit full JSON specification** (syntax, keywords, types, RE builtins, CLI subcommands, and active evolved capabilities from `.phase/evolution_registry.json`):
  `phasec agent-spec --format json`
- **Regenerate authoritative PURE-GBNF** directly from `grammar/phase.y` + `crates/phase-lexer/src/lib.rs` (0 LR cycles, 0 undefined refs, pure-GBNF keyword exclusion, mandatory `ws1` word boundaries, split inline/multiline comment auto-SEMI):
  `phasec agent-spec --gbnf grammar/phase.gbnf`

## 3. C FFI Binding Generation (`bindgen`)
- `phasec bindgen <header.h> [-o bindings.ph]`
- Parses C typedefs, enums, `#repr(C)` structs, and function prototypes into clean Phase `extern "C"` bindings that pass `phasec check`.

## 4. Universal Language Migration (`migrate`)
- `phasec migrate <file.{c,cpp,rs,py}> [-o out.ph] [--lossless] [--verify-equiv]`
- Translates C, C++, Rust, and Python numerical/systems functions into clean Phase `.ph` (plus canonical `.phir` Graph IR when `--lossless` is passed).
- `--verify-equiv` compiles and executes BOTH original (`clang`/`clang++`/`rustc`/`python3`) and migrated `.ph`, running differential grid/fuzz verification to prove 0 mismatches.

## 5. Binary-Exact Reverse-Engineering Lifting (`lift`)
- Native RE primitives (zero `extern "C"`, direct LLVM ops/intrinsics):
  `wrapping_add`, `wrapping_sub`, `wrapping_mul`, `rotl32/rotr32/rotl64/rotr64`, `bswap16/32/64`, `clz32/ctz32/clz64/ctz64/popcnt32/popcnt64`, `bitcast_f32_u32/bitcast_u32_f32/bitcast_f64_u64/bitcast_u64_f64`, `load_le32/load_be32/store_le32/store_be32`.
- RE layout & provenance attributes (preserved 1:1 in JSON & binary `.phir`):
  `#orig_addr(0x...)`, `#orig_sym("...")`, `#repr(C)`, `#packed`, `#offset(N)`.
- Lift LLVM IR (`.ll`), Mach-O ARM64 objects (`.o`), or ARM64 assembly (`.s`) to 100% parseable, compilable Phase `.ph` with structured CFG lowering:
  `phasec lift <file.{ll,o,s}> [-o out.ph] [--verify-equiv]`
- `--verify-equiv` compiles the lifted `.ph` via `phasec --emit-obj`, links against the original `.o`, and proves **0 bit diffs across 1,000+ fuzzed inputs**.

## 6. Proof-Checked Self-Evolution (`evolve`)
- `phasec evolve propose <cap.phcap.json>` — stages a `.phcap.json` capability proposal.
- `phasec evolve verify <cap.phcap.json>` — dry-runs all 4 gates without mutating `.phase/evolution_registry.json`:
  1. **Gate 1**: Isolated `grammar/phase.y` patch -> real `/usr/bin/bison -v` -> 0 S/R and 0 R/R conflicts.
  2. **Gate 2**: Real `witness_v6` strict effect-mask + algebraic/FP rewrite soundness proof + ARM64 HW SHA-256 receipt.
  3. **Gate 3**: Candidate patched grammar -> PURE-GBNF generation + Earley validation across 100% of `demos/` + `examples/`.
  4. **Gate 4**: Real `phasec check` M5 Pro latency benchmark (`<= +5.0%` regression ceiling).
- `phasec evolve install <cap.phcap.json>` — verifies all 4 gates and atomically commits (updating `gbnf_sha256` & `.phase/EVOLUTION_LOG.jsonl`) or rolls back atomically with verified pre == post SHA-256 and zero staging debris.
- `phasec evolve list` — lists generation, hashes, and active capabilities inherited by `phasec`.
- `phasec evolve rollback [--cap-id <id>]` — atomically restores the pre-install snapshot.
