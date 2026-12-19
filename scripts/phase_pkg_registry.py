#!/usr/bin/env python3
"""
Phase Content-Addressed Deterministic Package Registry & Lockfile Resolver.
Zero external dependencies; supports canonical SHA-256 package digests,
semver (^ / =) resolution with conflict/cycle detection, safe path validation,
and tamper-evident lockfile verification.
"""
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path

SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
SKIP_PARTS = {".git", ".phase_rd", "__pycache__", "target", "node_modules"}

def parse_semver(ver: str):
    m = SEMVER_RE.match(ver.strip())
    if not m:
        raise ValueError(f"invalid_semver:{ver}")
    return tuple(int(g) for g in m.groups())

def _matches_single(v: tuple, r: str) -> bool:
    r = r.strip()
    if r == "*":
        return True
    if r.endswith(".*"):
        parts = r[:-2].split(".")
        if len(parts) == 1 and parts[0].isdigit():
            return v[0] == int(parts[0])
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return v[0] == int(parts[0]) and v[1] == int(parts[1])
        raise ValueError(f"invalid_wildcard:{r}")
    if r.startswith(">="):
        return v >= parse_semver(r[2:])
    if r.startswith("<="):
        return v <= parse_semver(r[2:])
    if r.startswith(">"):
        return v > parse_semver(r[1:])
    if r.startswith("<"):
        return v < parse_semver(r[1:])
    if r.startswith("="):
        return v == parse_semver(r[1:])
    if r.startswith("~"):
        b = parse_semver(r[1:])
        return v >= b and v[0] == b[0] and v[1] == b[1]
    if r.startswith("^"):
        b = parse_semver(r[1:])
        if v < b:
            return False
        if b[0] > 0:
            return v[0] == b[0]
        if b[1] > 0:
            return v[0] == 0 and v[1] == b[1]
        return v == b
    return v == parse_semver(r)

def matches_constraint(ver: str, req: str) -> bool:
    v = parse_semver(ver)
    parts = [p.strip() for seg in req.split(",") for p in seg.split() if p.strip()]
    if not parts:
        raise ValueError(f"empty_constraint:{req}")
    return all(_matches_single(v, part) for part in parts)

def hash_package_dir(pkg_dir: Path):
    """Compute deterministic SHA-256 digest over all package files."""
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"missing_pkg_dir:{pkg_dir}")
    entries = []
    total_bytes = 0
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg_dir)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        rel_str = rel.as_posix()
        if rel_str.startswith("/") or ".." in rel.parts:
            raise ValueError(f"unsafe_path:{rel_str}")
        raw = p.read_bytes()
        total_bytes += len(raw)
        entries.append((rel_str, len(raw), hashlib.sha256(raw).hexdigest()))
    payload = "\n".join(f"{r}:{sz}:{h}" for r, sz, h in entries).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "sha256": digest,
        "entries": entries,
    }

def validate_safe_relpath(rel_path: str) -> bool:
    if not rel_path or "\x00" in rel_path or rel_path.startswith("/") or "\\" in rel_path:
        return False
    if len(rel_path) >= 2 and rel_path[0].isalpha() and rel_path[1] == ":":
        return False
    if rel_path == "." or rel_path.startswith("./"):
        return False
    parts = Path(rel_path).parts
    return ".." not in parts and all(part not in ("", ".") for part in parts)

def resolve_deps(registry: dict, root_deps: dict):
    """
    Deterministic semver resolver selecting highest compatible version.
    Detects missing packages, version conflicts, and dependency cycles.
    """
    chosen = {}
    visiting = set()
    visited = set()

    def visit(pkg: str, req: str):
        if pkg not in registry:
            raise KeyError(f"missing_package:{pkg}")
        if pkg in visiting:
            raise RuntimeError(f"dependency_cycle:{pkg}")
        if pkg in chosen:
            if not matches_constraint(chosen[pkg]["version"], req):
                raise RuntimeError(f"version_conflict:{pkg}:{chosen[pkg]['version']}_vs_{req}")
            return
        cands = [
            meta for meta in registry[pkg]
            if matches_constraint(meta["version"], req) and not meta.get("yanked", False)
        ]
        if not cands:
            raise RuntimeError(f"unsatisfiable:{pkg}:{req}")
        best = max(cands, key=lambda m: parse_semver(m["version"]))
        visiting.add(pkg)
        chosen[pkg] = {
            "name": pkg,
            "version": best["version"],
            "sha256": best["sha256"],
            "deps": dict(sorted(best.get("deps", {}).items())),
        }
        for d_name, d_req in sorted(best.get("deps", {}).items()):
            visit(d_name, d_req)
        visiting.remove(pkg)
        visited.add(pkg)

    for name, req in sorted(root_deps.items()):
        visit(name, req)

    lock = {
        "lock_version": 1,
        "packages": [chosen[k] for k in sorted(chosen.keys())],
    }
    lock_bytes = json.dumps(lock, sort_keys=True, separators=(",", ":")).encode("utf-8")
    lock["lock_sha256"] = hashlib.sha256(lock_bytes).hexdigest()
    return lock

def verify_lock_entry(entry: dict, pkg_dir: Path) -> bool:
    actual = hash_package_dir(pkg_dir)
    return actual["sha256"] == entry["sha256"]

def verify_lockfile_integrity(lock: dict) -> bool:
    if not isinstance(lock, dict) or "lock_sha256" not in lock:
        return False
    expected = lock["lock_sha256"]
    body = {k: v for k, v in lock.items() if k != "lock_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest() == expected

def run_selftest():
    t0 = time.perf_counter()
    results = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        p_math = root / "phase-math"
        p_math.mkdir()
        (p_math / "lib.ph").write_text("fn add(a: i64, b: i64) -> i64 { return a + b }\n")
        h_math = hash_package_dir(p_math)
        results["content_hash_deterministic"] = (h_math["sha256"] == hash_package_dir(p_math)["sha256"])

        reg = {
            "phase-math": [
                {"version": "1.0.0", "sha256": "aaa", "deps": {}},
                {"version": "1.2.3", "sha256": h_math["sha256"], "deps": {}},
                {"version": "2.0.0", "sha256": "bbb", "deps": {}},
            ],
            "phase-json": [
                {"version": "0.3.1", "sha256": "ccc", "deps": {"phase-math": "^1.0.0"}},
            ],
            "phase-cyc-a": [
                {"version": "1.0.0", "sha256": "ddd", "deps": {"phase-cyc-b": "^1.0.0"}},
            ],
            "phase-cyc-b": [
                {"version": "1.0.0", "sha256": "eee", "deps": {"phase-cyc-a": "^1.0.0"}},
            ],
        }

        # 1. Highest compatible caret resolution (^1.0.0 -> 1.2.3, excludes 2.0.0)
        lock = resolve_deps(reg, {"phase-json": "^0.3.0"})
        picked_math = [p for p in lock["packages"] if p["name"] == "phase-math"][0]
        results["semver_caret_resolution"] = (picked_math["version"] == "1.2.3")

        # 2. Conflict rejection (^1.0.0 vs =2.0.0)
        try:
            resolve_deps(reg, {"phase-json": "^0.3.0", "phase-math": "=2.0.0"})
            results["conflict_rejected"] = False
        except RuntimeError as e:
            results["conflict_rejected"] = "version_conflict" in str(e)

        # 3. Cycle rejection
        try:
            resolve_deps(reg, {"phase-cyc-a": "^1.0.0"})
            results["cycle_rejected"] = False
        except RuntimeError as e:
            results["cycle_rejected"] = "dependency_cycle" in str(e)

        # 4. Path traversal guard
        results["path_traversal_rejected"] = (
            not validate_safe_relpath("../secret")
            and not validate_safe_relpath("/etc/passwd")
            and validate_safe_relpath("src/lib.ph")
        )

        # 5. Clean lock verification passes
        results["lock_verify_clean"] = verify_lock_entry(picked_math, p_math)

        # 6. Tamper detection catches single-byte modification
        (p_math / "lib.ph").write_text("fn add(a: i64, b: i64) -> i64 { return a - b }\n")
        results["tamper_detected"] = not verify_lock_entry(picked_math, p_math)

        # 7. Tilde & range constraints (~, >=, <)
        results["tilde_and_range_constraints"] = (
            matches_constraint("1.2.3", "~1.2.0")
            and not matches_constraint("1.3.0", "~1.2.0")
            and matches_constraint("1.2.3", ">=1.0.0,<2.0.0")
            and not matches_constraint("2.0.0", ">=1.0.0,<2.0.0")
        )

        # 8. Lockfile metadata integrity check catches swapped digest/version
        bad_lock = json.loads(json.dumps(lock))
        bad_lock["packages"][0]["sha256"] = "0" * 64
        results["lock_metadata_integrity"] = (
            verify_lockfile_integrity(lock) and not verify_lockfile_integrity(bad_lock)
        )

        # 9. Missing package rejected explicitly
        try:
            resolve_deps(reg, {"phase-does-not-exist": "^1.0.0"})
            results["missing_package_rejected"] = False
        except KeyError as e:
            results["missing_package_rejected"] = "missing_package" in str(e)

        # 10. Wildcard constraints (*, 1.*, 1.2.*)
        results["wildcard_constraints"] = (
            matches_constraint("1.2.3", "*")
            and matches_constraint("1.2.3", "1.*")
            and not matches_constraint("2.0.0", "1.*")
            and matches_constraint("1.2.9", "1.2.*")
            and not matches_constraint("1.3.0", "1.2.*")
        )

        # 11. Yanked version supply-chain guard skips yanked release
        reg_yank = json.loads(json.dumps(reg))
        for meta in reg_yank["phase-math"]:
            if meta["version"] == "1.2.3":
                meta["yanked"] = True
        try:
            lock_y = resolve_deps(reg_yank, {"phase-math": "^1.0.0"})
            picked_y = next(x for x in lock_y["packages"] if x["name"] == "phase-math")
            results["yanked_version_skipped"] = (picked_y["version"] != "1.2.3")
        except RuntimeError as e:
            results["yanked_version_skipped"] = ("unsatisfiable" in str(e))

        # 12. Extended path-safety guards (null bytes, backslash, drive-letter roots, leading ./)
        results["extended_path_guards"] = (
            not validate_safe_relpath("pkg\x00.ph")
            and not validate_safe_relpath("a\\..\\evil.ph")
            and not validate_safe_relpath("C:/Windows/System32/cmd.exe")
            and not validate_safe_relpath("D:\\secret.ph")
            and not validate_safe_relpath("./main.ph")
            and validate_safe_relpath("src/lib/math.ph")
        )

        # 13. Diamond dependency order-independence (insertion order cannot alter lock_sha256)
        dreg = {
            "a": [{"version": "1.0.0", "deps": {"shared": "^1.0.0"}, "sha256": "aaa1"}],
            "b": [{"version": "1.0.0", "deps": {"shared": ">=1.2.0 <2.0.0"}, "sha256": "bbb1"}],
            "shared": [
                {"version": "1.0.0", "deps": {}, "sha256": "sss100"},
                {"version": "1.2.0", "deps": {}, "sha256": "sss120"},
                {"version": "1.4.0", "deps": {}, "sha256": "sss140"},
                {"version": "2.0.0", "deps": {}, "sha256": "sss200"},
            ],
        }
        lock_ab = resolve_deps(dreg, {"a": "^1.0.0", "b": "^1.0.0"})
        lock_ba = resolve_deps(dreg, {"b": "^1.0.0", "a": "^1.0.0"})
        shared_ab = next(x for x in lock_ab["packages"] if x["name"] == "shared")
        results["diamond_order_independence"] = (
            shared_ab["version"] == "1.4.0"
            and lock_ab["lock_sha256"] == lock_ba["lock_sha256"]
        )

        # 14. All-yanked matching versions MUST fail resolution (never install yanked)
        all_yanked_reg = {
            "only-yanked": [
                {"version": "1.0.0", "deps": {}, "sha256": "yk100", "yanked": True},
                {"version": "1.1.0", "deps": {}, "sha256": "yk110", "yanked": True},
            ]
        }
        try:
            resolve_deps(all_yanked_reg, {"only-yanked": "^1.0.0"})
            results["yanked_all_rejected"] = False
        except RuntimeError as e:
            results["yanked_all_rejected"] = ("unsatisfiable" in str(e))

        # 15. Lockfile tamper on package version/sha256 MUST fail verify_lock
        tampered_ver = json.loads(json.dumps(lock))
        tampered_ver["packages"][0]["version"] = "9.9.9"
        results["lock_version_tamper_detected"] = (not verify_lockfile_integrity(tampered_ver))

        # 16. Strict caret boundary: ^1.2.0 MUST reject 2.0.0 (no silent major jump)
        major_reg = {
            "core": [
                {"version": "1.1.0", "deps": {}, "sha256": "c110"},
                {"version": "2.0.0", "deps": {}, "sha256": "c200"},
            ]
        }
        try:
            resolve_deps(major_reg, {"core": "^1.2.0"})
            results["caret_major_jump_blocked"] = False
        except RuntimeError as e:
            results["caret_major_jump_blocked"] = ("unsatisfiable" in str(e))

        # 17. Lockfile tamper on package sha256 (with version intact) MUST fail verify_lock
        tampered_sha = json.loads(json.dumps(lock))
        tampered_sha["packages"][0]["sha256"] = "0" * 64
        results["lock_sha256_tamper_detected"] = (not verify_lockfile_integrity(tampered_sha))

        # 18. Strict 0.x caret boundary: ^0.2.3 MUST reject 0.3.0 (minor bump is breaking in 0.x)
        zero_reg = {
            "core": [
                {"version": "0.2.2", "deps": {}, "sha256": "c022"},
                {"version": "0.3.0", "deps": {}, "sha256": "c030"},
            ]
        }
        try:
            resolve_deps(zero_reg, {"core": "^0.2.3"})
            results["caret_zero_minor_jump_blocked"] = False
        except RuntimeError as e:
            results["caret_zero_minor_jump_blocked"] = ("unsatisfiable" in str(e))

        # 19. Lockfile missing a package entry (dropped dep) MUST fail verify_lock
        dropped_pkg = json.loads(json.dumps(lock))
        dropped_pkg["packages"] = dropped_pkg["packages"][1:]
        results["lock_missing_pkg_detected"] = (not verify_lockfile_integrity(dropped_pkg))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(json.dumps({
        "passed": f"{passed}/{total}",
        "elapsed_ms": round(elapsed_ms, 2),
        "lock_sha256": lock["lock_sha256"],
        "checks": results,
    }, indent=2))
    return 0 if passed == total else 1

if __name__ == "__main__":
    raise SystemExit(run_selftest())
