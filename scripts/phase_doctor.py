#!/usr/bin/env python3
"""One-command AX/DX/UX environment doctor for Phase Language (stdlib only).

Checks phasec PATH/symlink freshness, installed cross-language toolchains,
git HEAD state, and agent-spec latency. Supports --json for AI agents.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return proc.returncode, proc.stdout.strip(), ms
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return -1, str(exc), ms


def main() -> int:
    as_json = "--json" in sys.argv[1:]
    do_fix = "--fix" in sys.argv[1:]
    repo_root = Path(__file__).resolve().parent.parent
    expected_bin = repo_root / "target" / "release" / "phasec"

    which_phasec = shutil.which("phasec")
    resolved_phasec = str(Path(which_phasec).resolve()) if which_phasec else None
    expected_resolved = str(expected_bin.resolve()) if expected_bin.exists() else None
    symlink_ok = bool(resolved_phasec and expected_resolved and resolved_phasec == expected_resolved)

    ver_rc, ver_out, ver_ms = (
        run_cmd([which_phasec, "--version"]) if which_phasec else (-1, "missing", 0.0)
    )
    spec_rc, spec_out, spec_ms = (
        run_cmd([which_phasec, "agent-spec"]) if which_phasec else (-1, "", 0.0)
    )
    spec_bytes = len(spec_out.encode("utf-8")) if spec_rc == 0 else 0

    tools = ["clang", "clang++", "rustc", "cargo", "swiftc", "go", "dotnet", "node", "bun", "zig", "dart", "python3", "gh"]
    toolchains = {t: (shutil.which(t) is not None) for t in tools}
    colab_path = Path.home() / ".local" / "bin" / "colab"
    toolchains["colab"] = (shutil.which("colab") is not None) or colab_path.exists()

    smoke_file = repo_root / "examples" / "agent_opt" / "01_gamedev_rollback_physics.ph"
    smoke_ok = False
    smoke_ms = 0.0
    if which_phasec and smoke_file.exists():
        s_rc, s_out, smoke_ms = run_cmd([which_phasec, "check", "--format", "json", str(smoke_file)])
        if s_rc == 0:
            try:
                sd = json.loads(s_out)
                smoke_ok = (sd.get("schema_version") == 1 and sd.get("ok") is True and sd.get("diagnostics") == [])
            except Exception:
                smoke_ok = False

    git_rc, git_head, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root)
    _, git_status, _ = run_cmd(["git", "status", "--short"], cwd=repo_root)
    dirty_files = [line for line in git_status.splitlines() if line.strip()]

    applied_fixes: list[str] = []
    if do_fix and expected_bin.exists() and (not which_phasec or not symlink_ok):
        link_dst = Path(which_phasec) if which_phasec else (Path.home() / ".local" / "bin" / "phasec")
        link_dst.parent.mkdir(parents=True, exist_ok=True)
        if link_dst.is_symlink() or link_dst.exists():
            link_dst.unlink()
        link_dst.symlink_to(expected_bin)
        which_phasec = str(link_dst)
        resolved_phasec = str(link_dst.resolve())
        symlink_ok = (resolved_phasec == expected_resolved)
        ver_rc, ver_out, ver_ms = run_cmd([which_phasec, "--version"])
        spec_rc, spec_out, spec_ms = run_cmd([which_phasec, "agent-spec"])
        spec_bytes = len(spec_out.encode("utf-8")) if spec_rc == 0 else 0
        applied_fixes.append(f"symlinked {link_dst} -> {expected_bin}")

    issues: list[dict[str, str]] = []
    if not which_phasec:
        issues.append({
            "code": "PHASEC_NOT_ON_PATH",
            "message": "phasec binary not found on PATH",
            "fix": f"ln -sfn {expected_bin} ~/.local/bin/phasec",
        })
    elif not symlink_ok and expected_bin.exists():
        issues.append({
            "code": "PHASEC_STALE_SYMLINK",
            "message": f"phasec resolves to {resolved_phasec} instead of {expected_resolved}",
            "fix": f"ln -sfn {expected_bin} {which_phasec}",
        })

    report = {
        "ok": len(issues) == 0 and ver_rc == 0 and (smoke_ok or not smoke_file.exists()),
        "repo_root": str(repo_root),
        "git_head": git_head if git_rc == 0 else None,
        "dirty_file_count": len(dirty_files),
        "phasec": {
            "path": which_phasec,
            "resolved": resolved_phasec,
            "expected": expected_resolved,
            "symlink_fresh": symlink_ok,
            "version": ver_out if ver_rc == 0 else None,
            "version_ms": round(ver_ms, 2),
            "agent_spec_ok": spec_rc == 0,
            "agent_spec_bytes": spec_bytes,
            "agent_spec_ms": round(spec_ms, 2),
            "smoke_check_ok": smoke_ok,
            "smoke_check_ms": round(smoke_ms, 2),
        },
        "toolchains": toolchains,
        "applied_fixes": applied_fixes,
        "issues": issues,
    }

    if as_json:
        print(json.dumps(report, indent=2))
    else:
        status = "OK" if report["ok"] else "ISSUES_FOUND"
        print(f"phase_doctor: {status} (HEAD={report['git_head']}, dirty={report['dirty_file_count']})")
        print(f"  phasec  : {report['phasec']['resolved']} (fresh={symlink_ok}, {report['phasec']['version']})")
        print(f"  ax-spec : ok={report['phasec']['agent_spec_ok']} ({spec_bytes} B, {report['phasec']['agent_spec_ms']} ms) | smoke={smoke_ok} ({report['phasec']['smoke_check_ms']} ms)")
        avail = [k for k, v in toolchains.items() if v]
        miss = [k for k, v in toolchains.items() if not v]
        print(f"  tools   : present={','.join(avail)} | missing={','.join(miss)}")
        for af in applied_fixes:
            print(f"  APPLIED : {af}")
        for iss in issues:
            print(f"  FIX [{iss['code']}]: {iss['fix']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
