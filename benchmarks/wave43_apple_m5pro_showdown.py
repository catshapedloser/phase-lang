#!/usr/bin/env python3
import csv
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path("/Users/anastasia/phase-lang")
OUT_JSON = ROOT / "benchmarks/wave43_apple_m5pro_results.json"
OUT_CSV = ROOT / "benchmarks/wave43_apple_m5pro_results.csv"

SUITES = [
    ("systems_radix_sort_1t", "Systems", "benchmarks/systems/bench_sys_radix_sort", "1T vs 1T"),
    ("systems_graph_pagerank", "Systems/Graph", "benchmarks/systems/bench_sys_graph_pagerank", "Phase par_for vs 1T"),
    ("gfx_3d_bvh4_raytrace", "3D Graphics", "benchmarks/graphics_games/bench_3d_bvh4_raytrace", "Phase par_for vs 1T"),
    ("gfx_3d_rasterizer", "3D Graphics", "benchmarks/graphics_games/bench_3d_rasterizer", "Phase par_for vs 1T"),
    ("ai_transformer_block", "AI/ML", "benchmarks/web_ai/bench_ai_transformer_block", "Phase par_for vs 1T"),
    ("robotics_riccati_lqr", "Robotics", "benchmarks/science_robotics/bench_robotics_riccati_lqr", "Phase par_for vs 1T"),
]

LANG_ORDER = ["Phase", "C", "C++20", "Rust", "Go", "Swift", "Bun", "Node.js"]


def extract_checksum(text: str) -> str:
    text = text.strip()
    m = re.search(r"checksum=([-0-9]+)", text)
    if m:
        return m.group(1)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1]
    nums = re.findall(r"-?\d+", last)
    return nums[0] if nums else last


def percentile(vals, p):
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def run_cmd(cmd, timeout=60):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, ms


def build_lang(lang, base: Path, build_dir: Path, name: str):
    bin_path = build_dir / f"{name}_{lang.replace('+', 'p').replace('.', '_')}"
    if lang == "Phase":
        src = base.with_suffix(".ph")
        if not src.exists():
            return None, "missing"
        rc, out, err, _ = run_cmd(["phasec", "build", str(src), "-o", str(bin_path)], timeout=120)
        return ([str(bin_path)], None) if rc == 0 else (None, err[:200])
    if lang == "C":
        src = base.with_suffix(".c")
        rc, out, err, _ = run_cmd(["clang", "-O3", "-mcpu=native", str(src), "-lm", "-o", str(bin_path)], timeout=60)
        return ([str(bin_path)], None) if rc == 0 else (None, err[:200])
    if lang == "C++20":
        src = base.with_suffix(".cpp")
        rc, out, err, _ = run_cmd(["clang++", "-O3", "-std=c++20", "-mcpu=native", str(src), "-lm", "-o", str(bin_path)], timeout=60)
        return ([str(bin_path)], None) if rc == 0 else (None, err[:200])
    if lang == "Rust":
        src = base.with_suffix(".rs")
        rc, out, err, _ = run_cmd(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(bin_path)], timeout=90)
        return ([str(bin_path)], None) if rc == 0 else (None, err[:200])
    if lang == "Go":
        src = base.with_suffix(".go")
        rc, out, err, _ = run_cmd(["go", "build", "-o", str(bin_path), str(src)], timeout=90)
        return ([str(bin_path)], None) if rc == 0 else (None, err[:200])
    if lang == "Swift":
        src = base.with_suffix(".swift")
        rc, out, err, _ = run_cmd(["swiftc", "-O", str(src), "-o", str(bin_path)], timeout=120)
        return ([str(bin_path)], None) if rc == 0 else (None, err[:200])
    if lang == "Bun":
        src = base.with_suffix(".js")
        if not src.exists():
            return None, "missing"
        return (["bun", str(src)], None)
    if lang == "Node.js":
        src = base.with_suffix(".js")
        if not src.exists():
            return None, "missing"
        return (["node", str(src)], None)
    return None, "unknown"


def main():
    hw = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    mem_gb = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024**3), 1)
    print(f"Host: {hw} ({ncpu} cores, {mem_gb} GB RAM)")

    results = {
        "wave": 43,
        "date": "2026-12-18",
        "hardware": {"cpu": hw, "cores": ncpu, "mem_gb": mem_gb, "os": "macOS ARM64"},
        "toolchains": {
            "Phase": subprocess.check_output(["phasec", "--version"], text=True).strip().splitlines()[0],
            "C": subprocess.check_output(["clang", "--version"], text=True).strip().splitlines()[0],
            "C++20": subprocess.check_output(["clang++", "--version"], text=True).strip().splitlines()[0],
            "Rust": subprocess.check_output(["rustc", "--version"], text=True).strip().splitlines()[0],
            "Go": subprocess.check_output(["go", "version"], text=True).strip().splitlines()[0],
            "Swift": subprocess.check_output(["swift", "--version"], text=True).strip().splitlines()[0],
            "Bun": "bun " + subprocess.check_output(["bun", "--version"], text=True).strip(),
            "Node.js": "node " + subprocess.check_output(["node", "--version"], text=True).strip(),
        },
        "suites": [],
    }

    import sys
    wanted = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    if wanted and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text())
        existing = {s["id"]: s for s in prev.get("suites", [])}
    else:
        existing = {}
    csv_rows = []
    with tempfile.TemporaryDirectory(prefix="phase_w43_") as td:
        build_dir = Path(td)
        for sid, domain, rel, mode in SUITES:
            if wanted and sid not in wanted:
                continue
            print(f"\n=== {sid} ({domain}, {mode}) ===")
            base = ROOT / rel
            suite_entry = {"id": sid, "domain": domain, "mode": mode, "results": {}, "checksum_match": False}
            checksums = {}
            for lang in LANG_ORDER:
                cmd, err = build_lang(lang, base, build_dir, sid)
                if cmd is None:
                    print(f"  {lang:8s}: BUILD FAIL ({err})")
                    suite_entry["results"][lang] = {"status": "build_fail", "error": err}
                    continue
                # 2 warmups
                ok = True
                for _ in range(2):
                    rc, out, rerr, _ = run_cmd(cmd, timeout=45)
                    if rc != 0:
                        print(f"  {lang:8s}: RUN FAIL ({rerr[:120]})")
                        suite_entry["results"][lang] = {"status": "run_fail", "error": rerr[:200]}
                        ok = False
                        break
                if not ok:
                    continue
                times = []
                chk = ""
                for _ in range(5):
                    rc, out, rerr, ms = run_cmd(cmd, timeout=45)
                    if rc != 0:
                        ok = False
                        break
                    times.append(ms)
                    chk = extract_checksum(out)
                if not ok or not times:
                    continue
                med = statistics.median(times)
                p95 = percentile(times, 95)
                checksums[lang] = chk
                suite_entry["results"][lang] = {
                    "status": "ok",
                    "median_ms": round(med, 3),
                    "p95_ms": round(p95, 3),
                    "min_ms": round(min(times), 3),
                    "max_ms": round(max(times), 3),
                    "checksum": chk,
                }
                print(f"  {lang:8s}: median={med:7.3f} ms  p95={p95:7.3f} ms  chk={chk}")

            uniq = set(checksums.values())
            suite_entry["checksum_match"] = len(uniq) == 1 and len(checksums) >= 2
            suite_entry["expected_checksum"] = next(iter(uniq)) if len(uniq) == 1 else "MISMATCH"
            phase_med = suite_entry["results"].get("Phase", {}).get("median_ms")
            for lang, data in suite_entry["results"].items():
                if data.get("status") == "ok" and phase_med:
                    speedup = round(data["median_ms"] / phase_med, 2)
                    data["phase_speedup"] = speedup
                    csv_rows.append([
                        sid, domain, mode, lang,
                        data["median_ms"], data["p95_ms"], data["min_ms"], data["max_ms"],
                        data["checksum"], speedup, suite_entry["checksum_match"],
                    ])
            print(f"  PARITY: {'EXACT MATCH' if suite_entry['checksum_match'] else 'CHECK: ' + str(checksums)}")
            existing[sid] = suite_entry

    ordered = [existing[sid] for sid, _, _, _ in SUITES if sid in existing]
    results["suites"] = ordered
    csv_rows = []
    for s in ordered:
        for lang, data in s["results"].items():
            if data.get("status") == "ok":
                csv_rows.append([
                    s["id"], s["domain"], s["mode"], lang,
                    data["median_ms"], data["p95_ms"], data["min_ms"], data["max_ms"],
                    data["checksum"], data.get("phase_speedup", ""), s["checksum_match"],
                ])
    OUT_JSON.write_text(json.dumps(results, indent=2))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite_id", "domain", "mode", "language", "median_ms", "p95_ms", "min_ms", "max_ms", "checksum", "phase_speedup", "checksum_match"])
        w.writerows(csv_rows)
    print(f"\nSaved {OUT_JSON} and {OUT_CSV}")


if __name__ == "__main__":
    main()
