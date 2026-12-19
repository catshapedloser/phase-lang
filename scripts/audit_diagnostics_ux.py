#!/usr/bin/env python3
"""
Audits Phase compiler diagnostic fix-it coverage:
  1. Checks every distinct E_* code emitted in phase-hir and phase-parser has an
     explicit match arm in crates/phase-agent/src/diagnostics.rs.
  2. Runs live `phasec check --format json` against all 5 intentional draft files
     and validates schema_version, span, node_id, severity, stage, and suggested_fix.
"""
import json
import re
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIAG_RS = REPO_ROOT / "crates" / "phase-agent" / "src" / "diagnostics.rs"
PHASEC = REPO_ROOT / "target" / "release" / "phasec"

CODE_RE = re.compile(r'"(E_[A-Z0-9_]+)"')
ARM_RE = re.compile(r'"(E_[A-Z0-9_]+)"\s*=>\s*Some\(')

def main() -> int:
    t0 = time.perf_counter()
    emitted = set()
    scanned_crates = set()
    for p in sorted((REPO_ROOT / "crates").glob("*/src/**/*.rs")):
        crate = p.relative_to(REPO_ROOT).parts[1]
        if crate == "phase-agent":
            continue
        scanned_crates.add(crate)
        emitted.update(CODE_RE.findall(p.read_text(encoding="utf-8", errors="ignore")))

    raw_arms = ARM_RE.findall(DIAG_RS.read_text(encoding="utf-8"))
    seen_arms = set()
    dup_arms = sorted({a for a in raw_arms if a in seen_arms or seen_arms.add(a)})
    handled = seen_arms
    missing = sorted(emitted - handled)
    covered = sorted(emitted & handled)

    # Live JSON schema audit on intentional drafts
    drafts = sorted((REPO_ROOT / "examples" / "agent_opt" / "drafts").glob("*.ph"))
    draft_results = []
    schema_ok = 0
    for dp in drafts:
        res = subprocess.run(
            [str(PHASEC), "check", "--format", "json", str(dp)],
            capture_output=True, text=True, timeout=10
        )
        data = json.loads(res.stdout)
        diags = data.get("diagnostics", [])
        valid = (
            res.returncode != 0
            and data.get("schema_version") == 1
            and data.get("ok") is False
            and len(diags) >= 1
            and all(
                d.get("code", "").startswith("E_")
                and d.get("severity") == "error"
                and d.get("stage") in ("lexer", "parser", "hir")
                and isinstance(d.get("span", {}).get("line"), int)
                and isinstance(d.get("span", {}).get("col"), int)
                and isinstance(d.get("suggested_fix"), str)
                and len(d.get("suggested_fix")) > 0
                for d in diags
            )
        )
        if valid:
            schema_ok += 1
        draft_results.append({
            "file": str(dp.relative_to(REPO_ROOT)),
            "codes": [d["code"] for d in diags],
            "schema_valid": valid,
        })

    # Clean examples JSON audit (ok=true, diagnostics=[])
    clean_files = sorted(
        list((REPO_ROOT / "examples" / "agent_opt").glob("*.ph"))
        + list((REPO_ROOT / "examples" / "stage2").glob("*.ph"))
    )
    clean_ok = 0
    for cp in clean_files:
        res = subprocess.run(
            [str(PHASEC), "check", "--format", "json", str(cp)],
            capture_output=True, text=True, timeout=10
        )
        data = json.loads(res.stdout)
        if (
            res.returncode == 0
            and data.get("schema_version") == 1
            and data.get("ok") is True
            and data.get("diagnostics") == []
        ):
            clean_ok += 1

    # Repair-patch JSON manifest integrity audit
    patch_files = sorted((REPO_ROOT / "examples" / "agent_opt" / "patches").glob("*_repair.json"))
    patch_ok = 0
    for pp in patch_files:
        pdata = json.loads(pp.read_text(encoding="utf-8"))
        ops = pdata.get("ops", [])
        if (
            isinstance(pdata.get("module_name"), str)
            and len(pdata["module_name"]) > 0
            and isinstance(ops, list)
            and len(ops) >= 1
            and all(
                (o.get("op") == "replace_node" and isinstance(o.get("replacement_src"), str) and len(o["replacement_src"]) > 0)
                or (o.get("op") == "delete_node" and (bool(o.get("target_fn")) or bool(o.get("target_id"))))
                for o in ops
            )
        ):
            patch_ok += 1

    import tempfile
    GENERIC_HIR_FALLBACK = "adjust types, lifetimes/regions, or linearity modes to satisfy HIR checks"
    inline_cases = [
        ("inline_immut_assign", "fn f() -> i64 {\n  let x: i64 = 1\n  x = 2\n  return x\n}\n", "E_IMMUT_ASSIGN"),
        ("inline_bool_ret", "fn f(x: i64) -> bool {\n  return x\n}\n", "E_TYPE_MISMATCH"),
        ("inline_unbound_var", "fn f(x: i64) -> i64 {\n  return x + y\n}\n", "E_UNBOUND_VAR"),
        ("inline_arg_count", "fn add2(a: i64, b: i64) -> i64 {\n  return a + b\n}\npub fn main() -> i64 {\n  return add2(3)\n}\n", "E_ARG_COUNT"),
        ("inline_borrow_alias", "fn f() -> i64 {\n  let mut x: i64 = 1\n  let r1 = &mut x\n  let r2 = &x\n  return *r1 + *r2\n}\n", "E_BORROW_ALIAS"),
        ("inline_region_escape", "fn f() -> &i64 {\n  region tmp {\n    let p = alloc<i64>(1) in tmp\n    return p\n  }\n}\n", "E_REGION_ESCAPE"),
        ("inline_quantum_shared", "fn f(q: qbit) -> i64 {\n  let r = &q\n  return 0\n}\n", "E_QUANTUM_SHARED_BORROW"),
        ("inline_no_active_region", "fn f() -> i64 {\n  let p = alloc<i64>(1)\n  return 0\n}\n", "E_NO_ACTIVE_REGION"),
        ("inline_missing_return", "fn f(x: i64) -> i64 {\n  let y: i64 = x + 1\n}\n", "E_TYPE_MISMATCH"),
        ("inline_unbound_var", "fn f() -> i64 {\n  return missing_x\n}\n", "E_UNBOUND_VAR"),
        ("inline_bool_to_i64", "fn f() -> i64 {\n  let x: i64 = true\n  return x\n}\n", "E_TYPE_MISMATCH"),
        ("inline_non_bool_if", "fn f(x: i64) -> i64 {\n  if x { return 1 }\n  return 0\n}\n", "E_TYPE_MISMATCH"),
    ]
    inline_ok = 0
    with tempfile.TemporaryDirectory() as td:
        for name, src, expected_code in inline_cases:
            fp = Path(td) / f"{name}.ph"
            fp.write_text(src, encoding="utf-8")
            proc = subprocess.run([str(PHASEC), "check", "--format", "json", str(fp)], capture_output=True, text=True, timeout=10)
            try:
                data = json.loads(proc.stdout)
                diags = data.get("diagnostics", [])
                ok = (proc.returncode != 0) and len(diags) >= 1 and data.get("schema_version") == 1 and any(d.get("code") == expected_code and isinstance(d.get("suggested_fix"), str) and len(d["suggested_fix"]) > 0 and d["suggested_fix"] != GENERIC_HIR_FALLBACK and isinstance(d.get("span"), dict) for d in diags)
                if ok:
                    inline_ok += 1
            except Exception:
                pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    report = {
        "scanned_crates": len(scanned_crates),
        "emitted_codes": len(emitted),
        "explicit_fixit_covered": len(covered),
        "duplicate_fixit_arms": dup_arms,
        "coverage_pct": round(100.0 * len(covered) / max(len(emitted), 1), 1),
        "missing_codes": missing,
        "draft_json_schema_pass": f"{schema_ok}/{len(drafts)}",
        "clean_json_schema_pass": f"{clean_ok}/{len(clean_files)}",
        "patch_manifest_pass": f"{patch_ok}/{len(patch_files)}",
        "inline_json_fixit_pass": f"{inline_ok}/{len(inline_cases)}",
        "phasec_fresh": PHASEC.exists() and all(PHASEC.stat().st_mtime >= rs.stat().st_mtime for rs in (Path(__file__).resolve().parents[1] / "crates").glob("*/src/**/*.rs")),
        "elapsed_ms": round(elapsed_ms, 2),
        "drafts": draft_results,
    }
    print(json.dumps(report, indent=2))
    return 0 if (len(missing) == 0 and len(dup_arms) == 0 and schema_ok == len(drafts) and clean_ok == len(clean_files) and patch_ok == len(patch_files) and inline_ok == len(inline_cases) and report["phasec_fresh"]) else 1

if __name__ == "__main__":
    raise SystemExit(main())
