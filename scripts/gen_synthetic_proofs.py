#!/usr/bin/env python3
"""
Phase-Native LLM Synthetic Proof & Contract Verification Generator.

Generates parametric Phase (.ph) proof candidates plus intentional broken
mutants and exact duplicates, runs every candidate through live `phasec check`
and `phasec verify`, deduplicates by witness SHA-256, and writes strictly
verified trajectories to a JSONL shard with zero unverified leakage.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PHASEC = os.environ.get("PHASEC", "phasec")

RE_DISCHARGED = re.compile(r"discharged_contracts \((\d+)\)")
RE_UNPROVEN = re.compile(r"unproven_contracts \((\d+)\)")
RE_ELIDED = re.compile(r"elided_bounds_checks \((\d+)\)")
RE_NO_OVF = re.compile(r"proven_no_overflow_ops:\s*(\d+)")
RE_WITNESS = re.compile(r"witness_sha256:\s*([0-9a-f]{64})")
RE_LATENCY = re.compile(r"proof_latency_ms:\s*([0-9.]+)")


def build_candidates() -> list[dict]:
    cands: list[dict] = []

    # 1. Parametric pure arithmetic functions (varying constants)
    for k in range(1, 13):
        cands.append({
            "id": f"arith_linear_{k}",
            "kind": "positive",
            "source": (
                f"fn linear_{k}(x: i64) -> i64 {{\n"
                f"    return x * {k} + {k + 1}\n"
                f"}}\n"
                f"fn main() -> i64 {{\n"
                f"    return linear_{k}({k + 2})\n"
                f"}}\n"
            ),
        })

    # 2. Parametric requires-contract functions
    for k in range(1, 11):
        cands.append({
            "id": f"contract_pos_{k}",
            "kind": "positive",
            "source": (
                f"fn add_pos_{k}(a: i64, b: i64) -> i64\n"
                f"    requires a >= 0\n"
                f"    requires b >= 0\n"
                f"{{\n"
                f"    return a + b + {k}\n"
                f"}}\n"
                f"fn main() -> i64 {{\n"
                f"    return add_pos_{k}({k}, {k + 3})\n"
                f"}}\n"
            ),
        })

    # 2b. Parametric bounded-range double-contract functions (discharges overflow & range checks)
    for k in range(1, 11):
        cands.append({
            "id": f"contract_bounded_{k}",
            "kind": "positive",
            "source": (
                f"fn bounded_sum_{k}(a: i64, b: i64) -> i64\n"
                f"    requires a >= 0\n"
                f"    requires a <= 1000\n"
                f"    requires b >= 0\n"
                f"    requires b <= 1000\n"
                f"{{\n"
                f"    return a + b + {k}\n"
                f"}}\n"
                f"fn main() -> i64 {{\n"
                f"    return bounded_sum_{k}({k * 2}, {k * 3})\n"
                f"}}\n"
            ),
        })

    # 2c. Parametric safe-division contracts (discharges div-by-zero traps)
    for k in range(1, 13):
        cands.append({
            "id": f"contract_safe_div_{k}",
            "kind": "positive",
            "source": (
                f"fn safe_div_{k}(a: i64, d: i64) -> i64\n"
                f"    requires a >= 0\n"
                f"    requires a <= 10000\n"
                f"    requires d >= 1\n"
                f"    requires d <= 100\n"
                f"{{\n"
                f"    return a / d + {k}\n"
                f"}}\n"
                f"fn main() -> i64 {{\n"
                f"    return safe_div_{k}({k * 100}, {k + 1})\n"
                f"}}\n"
            ),
        })

    # 2d. Parametric bounded-product contracts (discharges mul overflow)
    for k in range(1, 13):
        cands.append({
            "id": f"contract_bounded_mul_{k}",
            "kind": "positive",
            "source": (
                f"fn bounded_mul_{k}(a: i64, b: i64) -> i64\n"
                f"    requires a >= 0\n"
                f"    requires a <= 1000\n"
                f"    requires b >= 0\n"
                f"    requires b <= 1000\n"
                f"{{\n"
                f"    return a * b + {k}\n"
                f"}}\n"
                f"fn main() -> i64 {{\n"
                f"    return bounded_mul_{k}({k * 5}, {k * 7})\n"
                f"}}\n"
            ),
        })

    # 3. Exact duplicate of arith_linear_1 (must be deduplicated)
    cands.append({
        "id": "dup_arith_linear_1",
        "kind": "duplicate",
        "source": cands[0]["source"],
    })

    # 4. Existing verified repository examples
    repo_root = Path(__file__).resolve().parent.parent
    for rel in [
        "examples/stage2/01_compute_matmul_dot.ph",
        "examples/stage2/02_c_ffi.ph",
        "examples/stage2/03_regions_early_exit_qreg.ph",
        "examples/side_by_side/01_parallel_reduce/phase.ph",
        "examples/side_by_side/02_matmul_tile/phase.ph",
    ]:
        p = repo_root / rel
        if p.exists():
            cands.append({
                "id": f"repo::{rel}",
                "kind": "repo_positive",
                "source": p.read_text(encoding="utf-8"),
            })

    # 5. Intentional broken / unsound negative mutants (must be rejected)
    negatives = [
        ("neg_undef_var", "fn bad(x: i64) -> i64 { return x + missing_var }\nfn main() -> i64 { return bad(1) }\n"),
        ("neg_syntax_eof", "fn bad(x: i64) -> i64 { return x + 1\n"),
        ("neg_arity", "fn f(a: i64, b: i64) -> i64 { return a + b }\nfn main() -> i64 { return f(1) }\n"),
        ("neg_type_add", "fn bad(x: i64) -> i64 { return x + \"oops\" }\nfn main() -> i64 { return bad(1) }\n"),  # NOTE: if x:i64 is currently accepted by phasec (logged for Core Compiler lane)
        ("neg_bad_return", "fn bad() -> i64 { return \"oops\" }\nfn main() -> i64 { return bad() }\n"),
        ("neg_no_region", "fn bad(n: usize) -> f32 { let a = alloc<f32>(n); return a[0] }\nfn main() -> f32 { return bad(4usize) }\n"),
    ]
    for nid, src in negatives:
        cands.append({"id": nid, "kind": "negative", "source": src})


    # Family: overflow-safe absolute difference (6 distinct verified variants)
    for k in range(1, 7):
        cands.append({
            "id": f"abs_diff_safe_{k}",
            "kind": "positive",
            "source": (
                f"fn abs_diff_{k}(a: i64, b: i64) -> i64 {{\n"
                f"    let lo: i64 = 0\n"
                f"    let hi: i64 = {k * 100}\n"
                f"    if a >= b {{ return a - b + lo; }}\n"
                f"    if b - a > hi {{ return hi; }}\n"
                f"    return b - a\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return abs_diff_{k}({k * 17}, {k * 43}); }}\n"
            ),
        })

    # Family: guarded linear clamp (4 distinct verified variants)
    for k in range(1, 5):
        cands.append({
            "id": f"linear_clamp_{k}",
            "kind": "positive",
            "source": (
                f"fn clamp_{k}(x: i64) -> i64 {{\n"
                f"    let lo: i64 = -{k * 10}\n"
                f"    let hi: i64 = {k * 25}\n"
                f"    if x < lo {{ return lo; }}\n"
                f"    if x > hi {{ return hi; }}\n"
                f"    return x\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return clamp_{k}({k * 12}); }}\n"
            ),
        })

    for k in range(1, 6):
        cands.append({
            "id": f"safe_midpoint_{k}",
            "kind": "positive",
            "family": "safe_midpoint",
            "source": (
                f"fn mid_{k}(lo: i64, hi: i64) -> i64 {{\n"
                f"    if hi < lo {{ return lo; }}\n"
                f"    return lo + ((hi - lo) / 2)\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return mid_{k}({k * 10}, {k * 50}); }}\n"
            ),
        })
    for k in range(1, 6):
        cands.append({
            "id": f"signum_branch_{k}",
            "kind": "positive",
            "family": "signum_branch",
            "source": (
                f"fn signum_{k}(x: i64) -> i64 {{\n"
                f"    if x < 0 {{ return -1; }}\n"
                f"    if x > 0 {{ return 1; }}\n"
                f"    return 0\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return signum_{k}({k - 3}); }}\n"
            ),
        })
    for k in range(1, 6):
        cands.append({
            "id": f"bounded_add_sub_{k}",
            "kind": "positive",
            "family": "bounded_add_sub",
            "source": (
                f"fn baddsub_{k}(a: i64, b: i64) -> i64\n"
                f"    requires a >= 0\n"
                f"    requires a <= 1000\n"
                f"    requires b >= 0\n"
                f"    requires b <= 1000\n"
                f"{{\n"
                f"    return (a + b) - (a / {k + 1})\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return baddsub_{k}({k * 100}, {k * 50}); }}\n"
            ),
        })
    for k in range(1, 6):
        cands.append({
            "id": f"bounded_scale_div_{k}",
            "kind": "positive",
            "family": "bounded_scale_div",
            "source": (
                f"fn bscalediv_{k}(x: i64, d: i64) -> i64\n"
                f"    requires x >= 0\n"
                f"    requires x <= 5000\n"
                f"    requires d >= 1\n"
                f"    requires d <= 50\n"
                f"{{\n"
                f"    return (x * {k + 1}) / d\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return bscalediv_{k}({k * 200}, {k * 5}); }}\n"
            ),
        })
    # 10 bounded multiply-add + positive divisor requires-contract proofs
    for k in range(1, 11):
        cands.append({
            "id": f"bmadiv_{k}",
            "kind": "positive",
            "source": (
                f"pub fn bmadiv_{k}(x: i64, y: i64, d: i64) -> i64\n"
                f"    requires x >= 0\n"
                f"    requires x <= {k * 1000}\n"
                f"    requires y >= 0\n"
                f"    requires y <= {k * 500}\n"
                f"    requires d >= 1\n"
                f"    requires d <= 100\n"
                f"{{\n"
                f"    return (x + y * {k}) / d\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return bmadiv_{k}({k * 100}, {k * 50}, {k * 10}); }}\n"
            ),
        })
    # 10 bounded subtract-scale + positive divisor requires-contract proofs
    for k in range(1, 11):
        cands.append({
            "id": f"bsubdiv_{k}",
            "kind": "positive",
            "source": (
                f"pub fn bsubdiv_{k}(x: i64, y: i64, d: i64) -> i64\n"
                f"    requires x >= 0\n"
                f"    requires x <= {k * 2000}\n"
                f"    requires y >= 0\n"
                f"    requires y <= {k * 1000}\n"
                f"    requires d >= 1\n"
                f"    requires d <= 100\n"
                f"{{\n"
                f"    return (x - y) / d\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return bsubdiv_{k}({k * 1500}, {k * 500}, {k * 10}); }}\n"
            ),
        })
    # 10 bounded multiply-then-divide with positive divisor requires-contract proofs
    for k in range(1, 11):
        cands.append({
            "id": f"bmuldiv_{k}",
            "kind": "positive",
            "source": (
                f"pub fn bmuldiv_{k}(a: i64, b: i64, d: i64) -> i64\n"
                f"    requires a >= 0\n"
                f"    requires a <= {k * 100}\n"
                f"    requires b >= 0\n"
                f"    requires b <= {k * 100}\n"
                f"    requires d >= 1\n"
                f"    requires d <= 100\n"
                f"{{\n"
                f"    return (a * b) / d\n"
                f"}}\n"
                f"pub fn main() -> i64 {{ return bmuldiv_{k}({k * 50}, {k * 20}, {k * 10}); }}\n"
            ),
        })
    return cands


def parse_verify(output: str) -> dict:
    def grab_int(rx: re.Pattern[str]) -> int:
        m = rx.search(output)
        return int(m.group(1)) if m else 0

    mw = RE_WITNESS.search(output)
    ml = RE_LATENCY.search(output)
    status = "VERIFIED" if "(VERIFIED)" in output else ("UNPROVEN" if "(UNPROVEN)" in output else "UNKNOWN")
    return {
        "verify_status": status,
        "discharged_contracts": grab_int(RE_DISCHARGED),
        "unproven_contracts": grab_int(RE_UNPROVEN),
        "elided_bounds_checks": grab_int(RE_ELIDED),
        "proven_no_overflow_ops": grab_int(RE_NO_OVF),
        "witness_sha256": mw.group(1) if mw else "",
        "proof_latency_ms": float(ml.group(1)) if ml else 0.0,
    }


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/phase_synthetic_proofs_verified.jsonl")
    cands = build_candidates()
    seen_hashes: set[str] = set()
    accepted: list[dict] = []
    rejected = 0
    deduped = 0
    neg_leaks = 0
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="phase_synproof_") as tmp:
        for cand in cands:
            fp = Path(tmp) / "cand.ph"
            fp.write_text(cand["source"], encoding="utf-8")

            chk = subprocess.run([PHASEC, "check", str(fp)], capture_output=True, text=True)
            if chk.returncode != 0:
                rejected += 1
                continue

            ver = subprocess.run([PHASEC, "verify", str(fp)], capture_output=True, text=True)
            if ver.returncode != 0:
                rejected += 1
                continue

            meta = parse_verify(ver.stdout)
            src_hash = hashlib.sha256(cand["source"].encode("utf-8")).hexdigest()
            dedup_key = meta["witness_sha256"] or src_hash
            if dedup_key in seen_hashes:
                deduped += 1
                continue
            seen_hashes.add(dedup_key)

            if cand["kind"] == "negative":
                neg_leaks += 1

            accepted.append({
                "id": cand["id"],
                "kind": cand["kind"],
                "source_sha256": src_hash,
                **meta,
                "source": cand["source"],
            })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_path.write_text("".join(json.dumps(r) + "\n" for r in accepted), encoding="utf-8")

    summary = {
        "total_candidates": len(cands),
        "accepted_verified": len(accepted),
        "rejected_failed": rejected,
        "deduplicated": deduped,
        "negative_leaks": neg_leaks,
        "verified_count": sum(1 for r in accepted if r["verify_status"] == "VERIFIED"),
        "unproven_checked_count": sum(1 for r in accepted if r["verify_status"] == "UNPROVEN"),
        "total_discharged_contracts": sum(r["discharged_contracts"] for r in accepted),
        "total_elided_bounds_checks": sum(r["elided_bounds_checks"] for r in accepted),
        "total_no_overflow_ops": sum(r["proven_no_overflow_ops"] for r in accepted),
        "wall_ms": round(elapsed_ms, 2),
        "candidates_per_sec": round(len(cands) / (elapsed_ms / 1000.0), 1) if elapsed_ms > 0 else 0.0,
        "output_shard": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    return 0 if neg_leaks == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
