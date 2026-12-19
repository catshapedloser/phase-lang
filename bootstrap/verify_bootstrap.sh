#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

PHASEC="./target/release/phasec"
SRC="bootstrap/phasec_self.ph"
OUT_O0="/tmp/phasec_stage1_o0"
OUT_O3="/tmp/phasec_stage1_o3"
OUT_SAN="/tmp/phasec_stage1_san"

echo "[1/4] Typechecking $SRC with stage0 $PHASEC..."
"$PHASEC" check "$SRC"

echo "[2/4] Building stage1 (-O0, -O3, and ASan+UBSan)..."
"$PHASEC" build --opt-level 0 -o "$OUT_O0" "$SRC"
"$PHASEC" build --opt-level 3 -o "$OUT_O3" "$SRC"
"$PHASEC" build --opt-level 1 --sanitize -o "$OUT_SAN" "$SRC"

echo "[3/4] Running stage1 (-O0, -O3, and sanitizer) on suite + self-lex..."
"$OUT_O0" "$SRC" > /tmp/stage1_o0.out
"$OUT_O3" "$SRC" > /tmp/stage1_o3.out
"$OUT_SAN" "$SRC" > /tmp/stage1_san.out

echo "[4/4] Verifying deterministic parity (O0 == O3 == ASan+UBSan)..."
diff -u /tmp/stage1_o0.out /tmp/stage1_o3.out
diff -u /tmp/stage1_o0.out /tmp/stage1_san.out

echo "BOOTSTRAP_VERIFY=PASS (O0 == O3 == SAN exact parity)"
cat /tmp/stage1_o3.out
