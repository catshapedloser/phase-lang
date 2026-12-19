#!/usr/bin/env python3
"""
Builds compiler-verified Phase DPO/SimPO preference pairs JSONL using live `phasec check`.
Pairs each passing `examples/agent_opt/NN_*.ph` (chosen) with its matching intentional
diagnostic-failing draft `examples/agent_opt/drafts/NN_*_draft.ph` (rejected).
Zero external dependencies; verifies chosen==PASS and rejected==FAIL before emitting.
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASEC = REPO_ROOT / "target" / "release" / "phasec"

PAIR_SPECS = [
    ("01_gamedev_rollback_physics", "Write a region-safe deterministic rollback physics kernel in Phase."),
    ("02_gamedev_raymarch_fields",  "Write an alias-free parallel raymarch field kernel in Phase."),
    ("03_ml_fused_mlp_gemm",        "Write a borrow-safe fused MLP GEMM kernel in Phase."),
    ("04_systems_csr_analytics",    "Write a region-escape-safe CSR graph analytics kernel in Phase."),
    ("05_quantum_mps_vqe",          "Write a no-cloning-safe quantum MPS VQE kernel in Phase."),
]

def run_phasec_check(path: Path):
    res = subprocess.run(
        [str(PHASEC), "check", str(path)],
        capture_output=True, text=True, timeout=10
    )
    diag = (res.stdout + res.stderr).strip().splitlines()
    first = diag[0] if diag else ""
    return res.returncode == 0, first

def format_chat(system_msg: str, user_msg: str, assistant_msg: str):
    prefix = (
        f"<|system|>\n{system_msg}<|end|>\n"
        f"<|user|>\n{user_msg}<|end|>\n"
        f"<|assistant|>\n"
    )
    suffix = "<|end|>\n"
    text = prefix + assistant_msg + suffix
    return {
        "text": text,
        "loss_start_byte": len(prefix.encode("utf-8")),
        "loss_end_byte": len((prefix + assistant_msg).encode("utf-8")),
    }

def main():
    t0 = time.perf_counter()
    if not PHASEC.is_file():
        raise SystemExit(f"missing compiler binary: {PHASEC}")

    system_msg = "You are Phase, a helpful assistant that writes verified, zero-bug Phase code."
    records = []
    for slug, prompt in PAIR_SPECS:
        chosen_path = REPO_ROOT / "examples" / "agent_opt" / f"{slug}.ph"
        rejected_path = REPO_ROOT / "examples" / "agent_opt" / "drafts" / f"{slug}_draft.ph"
        c_ok, c_diag = run_phasec_check(chosen_path)
        r_ok, r_diag = run_phasec_check(rejected_path)
        if not c_ok:
            raise SystemExit(f"chosen failed phasec check: {chosen_path} :: {c_diag}")
        if r_ok:
            raise SystemExit(f"rejected unexpectedly passed: {rejected_path}")

        chosen_src = chosen_path.read_text(encoding="utf-8")
        rejected_src = rejected_path.read_text(encoding="utf-8")
        c_chat = format_chat(system_msg, prompt, chosen_src)
        r_chat = format_chat(system_msg, prompt, rejected_src)
        records.append({
            "pair_id": slug,
            "prompt": prompt,
            "chosen_file": str(chosen_path.relative_to(REPO_ROOT)),
            "rejected_file": str(rejected_path.relative_to(REPO_ROOT)),
            "chosen_phasec_pass": c_ok,
            "rejected_phasec_pass": r_ok,
            "rejected_diag": r_diag,
            "chosen_bytes": len(chosen_src.encode("utf-8")),
            "rejected_bytes": len(rejected_src.encode("utf-8")),
            "chosen_loss_span": [c_chat["loss_start_byte"], c_chat["loss_end_byte"]],
            "rejected_loss_span": [r_chat["loss_start_byte"], r_chat["loss_end_byte"]],
            "chosen_sha256": hashlib.sha256(chosen_src.encode("utf-8")).hexdigest(),
            "rejected_sha256": hashlib.sha256(rejected_src.encode("utf-8")).hexdigest(),
        })

    import tempfile
    INLINE_SPECS = [
        (
            "06_mut_loop_counter",
            "Write a loop counter function in Phase that increments an accumulator cleanly.",
            "fn count_up(n: i64) -> i64 {\n  let mut acc: i64 = 0\n  let mut i: i64 = 0\n  while i < n {\n    acc = acc + i\n    i = i + 1\n  }\n  return acc\n}\n",
            "fn count_up(n: i64) -> i64 {\n  let acc: i64 = 0\n  let mut i: i64 = 0\n  while i < n {\n    acc = acc + i\n    i = i + 1\n  }\n  return acc\n}\n",
        ),
        (
            "07_bool_predicate_return",
            "Write a positive-integer predicate function returning bool in Phase.",
            "fn is_pos(x: i64) -> bool {\n  return x > 0\n}\n",
            "fn is_pos(x: i64) -> bool {\n  return x\n}\n",
        ),
        (
            "08_undef_ident_return",
            "Write a double_val function returning 2 * x in Phase.",
            "fn double_val(x: i64) -> i64 {\n  return x + x\n}\n",
            "fn double_val(x: i64) -> i64 {\n  return x + y\n}\n",
        ),
        (
            "09_call_arity_match",
            "Write an add2 helper and call it cleanly from main in Phase.",
            "fn add2(a: i64, b: i64) -> i64 {\n  return a + b\n}\npub fn main() -> i64 {\n  return add2(3, 4)\n}\n",
            "fn add2(a: i64, b: i64) -> i64 {\n  return a + b\n}\npub fn main() -> i64 {\n  return add2(3)\n}\n",
        ),
    ]
    with tempfile.TemporaryDirectory() as td:
        for slug, prompt, chosen_src, rejected_src in INLINE_SPECS:
            cp = Path(td) / f"{slug}_chosen.ph"
            rp = Path(td) / f"{slug}_rejected.ph"
            cp.write_text(chosen_src, encoding="utf-8")
            rp.write_text(rejected_src, encoding="utf-8")
            c_ok, c_diag = run_phasec_check(cp)
            r_ok, r_diag = run_phasec_check(rp)
            if not c_ok:
                raise SystemExit(f"inline chosen failed phasec check: {slug} :: {c_diag}")
            if r_ok:
                raise SystemExit(f"inline rejected unexpectedly passed: {slug}")
            c_chat = format_chat(system_msg, prompt, chosen_src)
            r_chat = format_chat(system_msg, prompt, rejected_src)
            records.append({
                "pair_id": slug,
                "prompt": prompt,
                "chosen_file": f"inline:{slug}_chosen.ph",
                "rejected_file": f"inline:{slug}_rejected.ph",
                "chosen_phasec_pass": c_ok,
                "rejected_phasec_pass": r_ok,
                "rejected_diag": r_diag,
                "chosen_bytes": len(chosen_src.encode("utf-8")),
                "rejected_bytes": len(rejected_src.encode("utf-8")),
                "chosen_loss_span": [c_chat["loss_start_byte"], c_chat["loss_end_byte"]],
                "rejected_loss_span": [r_chat["loss_start_byte"], r_chat["loss_end_byte"]],
                "chosen_sha256": hashlib.sha256(chosen_src.encode("utf-8")).hexdigest(),
                "rejected_sha256": hashlib.sha256(rejected_src.encode("utf-8")).hexdigest(),
            })

    jsonl_lines = [json.dumps(r, sort_keys=True) for r in records]
    payload = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(json.dumps({
        "pairs_verified": f"{len(records)}/{len(PAIR_SPECS) + len(INLINE_SPECS)}",
        "chosen_pass": sum(1 for r in records if r["chosen_phasec_pass"]),
        "rejected_fail": sum(1 for r in records if not r["rejected_phasec_pass"]),
        "elapsed_ms": round(elapsed_ms, 2),
        "dataset_sha256": digest,
        "rejected_diagnostics": [r["rejected_diag"] for r in records],
    }, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
