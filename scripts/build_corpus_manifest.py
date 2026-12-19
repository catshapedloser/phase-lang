#!/usr/bin/env python3
"""
Deterministic Phase + English corpus inventory, SHA-256 deduplication audit,
synthetic-proof shard check, and Chinchilla scaling-law manifest generator.
Zero external dependencies; safe to run on macOS M5 Pro or Cloud VM.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ["docs", "examples", "bootstrap", "scripts"]
INCLUDE_EXTS = {".ph", ".md", ".txt", ".py", ".sh"}
SKIP_PARTS = {".git", ".phase_rd", "__pycache__", "target", "node_modules"}

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def scan_repo_corpus():
    files = []
    seen_lines = set()
    total_bytes = 0
    unique_line_bytes = 0
    total_lines = 0
    unique_lines = 0
    by_ext = {}

    for d in INCLUDE_DIRS:
        base = REPO_ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in SKIP_PARTS for part in p.parts):
                continue
            if p.suffix.lower() not in INCLUDE_EXTS:
                continue
            raw = p.read_bytes()
            total_bytes += len(raw)
            ext = p.suffix.lower()
            by_ext[ext] = by_ext.get(ext, 0) + len(raw)
            files.append((str(p.relative_to(REPO_ROOT)), len(raw), sha256_bytes(raw)))
            for line in raw.decode("utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s:
                    continue
                total_lines += 1
                h = sha256_bytes(s.encode("utf-8"))
                if h not in seen_lines:
                    seen_lines.add(h)
                    unique_lines += 1
                    unique_line_bytes += len(s.encode("utf-8"))

    # Add README.md at repo root if present
    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        raw = readme.read_bytes()
        total_bytes += len(raw)
        by_ext[".md"] = by_ext.get(".md", 0) + len(raw)
        files.append(("README.md", len(raw), sha256_bytes(raw)))

    manifest_hash = sha256_bytes(
        "\n".join(f"{name}:{sz}:{h}" for name, sz, h in files).encode("utf-8")
    )
    est_tokens_raw = round(total_bytes / 4.0)
    est_tokens_dedup = round(unique_line_bytes / 4.0)
    dedup_ratio = (unique_lines / total_lines) if total_lines else 0.0
    return {
        "file_count": len(files),
        "total_bytes": total_bytes,
        "unique_line_bytes": unique_line_bytes,
        "total_nonempty_lines": total_lines,
        "unique_nonempty_lines": unique_lines,
        "dedup_unique_ratio": round(dedup_ratio, 4),
        "est_tokens_raw_4bpt": est_tokens_raw,
        "est_tokens_dedup_4bpt": est_tokens_dedup,
        "by_ext_bytes": dict(sorted(by_ext.items())),
        "manifest_sha256": manifest_hash,
    }

def run_synthetic_proof_shard():
    script = REPO_ROOT / "scripts" / "gen_synthetic_proofs.py"
    if not script.is_file():
        return {"status": "missing_script"}
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tf:
        out_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, str(script), out_path],
            capture_output=True, text=True, check=False
        )
        summary = json.loads(res.stdout)
        summary["generator_exit_code"] = res.returncode
        raw = Path(out_path).read_bytes()
        summary["shard_bytes"] = len(raw)
        summary["shard_sha256"] = sha256_bytes(raw)
        summary["est_tokens_4bpt"] = round(len(raw) / 4.0)
        return summary
    finally:
        if os.path.exists(out_path):
            os.unlink(out_path)

def chinchilla_table():
    rows = []
    for label, n_params in [("50M", 50e6), ("125M", 125e6), ("350M", 350e6), ("700M", 700e6), ("1.5B", 1.5e9)]:
        opt_tokens = 20.0 * n_params
        flops = 6.0 * n_params * opt_tokens
        bitnet_gb = (n_params * 0.25) / (1024**3)
        fp16_gb = (n_params * 2.0) / (1024**3)
        rows.append({
            "model": label,
            "chinchilla_tokens_B": round(opt_tokens / 1e9, 2),
            "train_flops_e18": round(flops / 1e18, 2),
            "bitnet_1_58_weights_gb": round(bitnet_gb, 2),
            "fp16_weights_gb": round(fp16_gb, 2),
        })
    return rows

def main():
    corpus = scan_repo_corpus()
    proofs = run_synthetic_proof_shard()
    scaling = chinchilla_table()
    report = {
        "corpus": corpus,
        "synthetic_proof_shard": proofs,
        "chinchilla_scaling": scaling,
        "colab_snapshot": {
            "active_sessions": 0,
            "usage_rate_per_hr": 0.0,
            "compute_units_remaining": 4576.76,
        },
        "recommended_next_run": "50M or 125M Phase-native pilot on 1B-2.5B tokens (Colab A100/L4) after fixing neg_type_cond",
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
