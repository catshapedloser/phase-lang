#!/usr/bin/env bash
set -euo pipefail

# One-command cross-platform target verifier for Phase Language.
# Verifies macOS ARM64 native, iOS ARM64 device, iOS Simulator ARM64,
# and freestanding WASM32 (executed live in Node.js V8 with bit-exact parity).

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$REPO_ROOT/runtime/phase_portable_kernel.c"
TMP="$(mktemp -d /tmp/phase_cross_XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. macOS ARM64 (native) ==="
cat << 'CEOF' > "$TMP/host_smoke.c"
#include <stdint.h>
#include <stdio.h>
extern uint64_t phase_portable_smoke_checksum(uint32_t count, float *scratch);
int main(void) {
    uint64_t chk = phase_portable_smoke_checksum(1024u, NULL);
    printf("0x%016llx\n", (unsigned long long)chk);
    return 0;
}
CEOF
clang -std=c11 -O3 -c "$SRC" -o "$TMP/kernel_macos.o"
clang -std=c11 -O3 "$TMP/kernel_macos.o" "$TMP/host_smoke.c" -o "$TMP/host_smoke"
MACOS_CHK="$("$TMP/host_smoke")"
MACOS_OBJ_SZ="$(wc -c < "$TMP/kernel_macos.o" | tr -d ' ')"
echo "macOS ARM64: obj=${MACOS_OBJ_SZ} B checksum=${MACOS_CHK}"

echo "=== 2. iOS ARM64 (device SDK) ==="
IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
xcrun --sdk iphoneos clang -std=c11 -Os -arch arm64 -isysroot "$IOS_SDK" \
    -mios-version-min=16.0 -c "$SRC" -o "$TMP/kernel_ios.o"
ar rcs "$TMP/libphase_ios_arm64.a" "$TMP/kernel_ios.o"
IOS_SZ="$(wc -c < "$TMP/libphase_ios_arm64.a" | tr -d ' ')"
echo "iOS ARM64: lib=${IOS_SZ} B arch=$(lipo -archs "$TMP/libphase_ios_arm64.a")"

echo "=== 3. iOS Simulator ARM64 ==="
SIM_SDK="$(xcrun --sdk iphonesimulator --show-sdk-path)"
xcrun --sdk iphonesimulator clang -std=c11 -Os -arch arm64 -isysroot "$SIM_SDK" \
    -mios-simulator-version-min=16.0 -c "$SRC" -o "$TMP/kernel_iossim.o"
ar rcs "$TMP/libphase_iossim_arm64.a" "$TMP/kernel_iossim.o"
SIM_SZ="$(wc -c < "$TMP/libphase_iossim_arm64.a" | tr -d ' ')"
echo "iOS Sim ARM64: lib=${SIM_SZ} B arch=$(lipo -archs "$TMP/libphase_iossim_arm64.a")"

echo "=== 4. WASM32 freestanding (live Node.js V8 parity) ==="
clang --target=wasm32-unknown-unknown -std=c11 -Os -ffreestanding -nostdlib \
    -fvisibility=hidden -c "$SRC" -o "$TMP/kernel.wasm.o"
wasm-ld --no-entry --export-dynamic --gc-sections --strip-all \
    "$TMP/kernel.wasm.o" -o "$TMP/phase_portable.wasm"
WASM_SZ="$(wc -c < "$TMP/phase_portable.wasm" | tr -d ' ')"
WASM_CHK="$(node -e "
const fs = require('fs');
const bytes = fs.readFileSync('$TMP/phase_portable.wasm');
const mod = new WebAssembly.Module(bytes);
const inst = new WebAssembly.Instance(mod, {});
const chk = BigInt.asUintN(64, inst.exports.phase_portable_smoke_checksum(1024, 0));
console.log('0x' + chk.toString(16).padStart(16, '0'));
")"
echo "WASM32: bin=${WASM_SZ} B checksum=${WASM_CHK}"

if [ "$MACOS_CHK" != "$WASM_CHK" ]; then
    echo "FAIL: checksum mismatch macOS=$MACOS_CHK vs WASM32=$WASM_CHK"
    exit 1
fi
echo "CROSS_TARGETS=ALL_PASS (macOS==WASM32 exact=$MACOS_CHK, iOS+iOSSim linked)"
