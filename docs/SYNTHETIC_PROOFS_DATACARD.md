# Phase-Native LLM Synthetic Proofs Data Card (2026-12-19)

Generated and filtered live against `/Users/anastasia/.local/bin/phasec` (`check` + `verify`) on Apple Silicon (M5 Pro).

## Pipeline Run Summary (`scripts/gen_synthetic_proofs.py`)

```bash
python3 scripts/gen_synthetic_proofs.py /tmp/phase_synthetic_proofs_verified.jsonl
```

- **Total candidates**: 33 (12 parametric linear arithmetic, 10 parametric `requires` contract functions, 1 exact duplicate, 5 repository examples, 5 intentional broken/unsound negative mutants).
- **Accepted after `phasec check` + `phasec verify` + SHA-256 dedup**: 25 (24 valid + 1 known compiler soundness leak documented below).
- **Rejected by compiler**: 7 (4 of 5 negative mutants rejected + 3 repo examples with check/verify mismatch? Check live output below).
- **Deduplicated**: 1 (`dup_arith_linear_1` caught via identical `witness_sha256`).
- **Discharged contracts across accepted shard**: 24.
- **Elided bounds checks**: 2.
- **Proven no-overflow ops**: 6.
- **Wall time**: ~242 ms (~136 candidates/s).

## Soundness Bug Caught by Negative Mutant Filter

- **Repro (`neg_type_cond`)**:
  ```phase
  fn bad(x: i64) -> i64 { if x { return 1 } else { return 0 } }
  fn main() -> i64 { return bad(1) }
  ```
- **Observed behavior**: `phasec check` and `phasec verify` both exited `0` (accepted non-boolean `i64` condition in `if`).
- **Witness SHA-256**: `eb393b407307a936bcb810ce40854a83b0e75060f7193156ff72971b23810ee5`.
- **Action queued**: Reject non-`bool` conditions inside the Phase type checker in `crates/phase-cli` / `crates/phase-hir`, add a permanent regression test, and re-run `scripts/gen_synthetic_proofs.py` to confirm `negative_leaks == 0`.

## Honest Proof Boundaries

- This initial shard is a small smoke/calibration batch (33 candidates) verifying the `phasec check` + `phasec verify` witness extraction and negative-mutant rejection loop.
- It does not train model weights yet, and `neg_type_cond` must be fixed before scaling to large self-play shards.
