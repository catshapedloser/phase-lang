#!/usr/bin/env bash
set -euo pipefail

# One-command 10-target cross-platform verifier for Phase Language.
# Live-executed parity: macOS ARM64 == freestanding WASM32 (Node.js V8).
# Compile/archive verified: macOS Universal (arm64+x86_64), iOS, iOS Sim,
# watchOS, tvOS, visionOS (xros), Linux x86_64/aarch64, Windows x86_64,
# and Android aarch64.

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$REPO_ROOT/runtime/phase_portable_kernel.c"
TMP="$(mktemp -d /tmp/phase_cross_XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

echo "=== 1. macOS ARM64 (native, live exec) ==="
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
clang -std=c11 -O3 -c "$SRC" -o "$TMP/kernel_macos_arm64.o"
clang -std=c11 -O3 "$TMP/kernel_macos_arm64.o" "$TMP/host_smoke.c" -o "$TMP/host_smoke"
MACOS_CHK="$("$TMP/host_smoke")"
MACOS_OBJ_SZ="$(wc -c < "$TMP/kernel_macos_arm64.o" | tr -d ' ')"
echo "macOS ARM64: obj=${MACOS_OBJ_SZ} B checksum=${MACOS_CHK}"

echo "=== 2. macOS Universal Binary (arm64 + x86_64 lipo) ==="
clang --target=x86_64-apple-darwin -std=c11 -Os -ffreestanding -fno-stack-protector -c "$SRC" -o "$TMP/kernel_macos_x86_64.o"
lipo -create -output "$TMP/kernel_macos_universal.o" "$TMP/kernel_macos_arm64.o" "$TMP/kernel_macos_x86_64.o"
UNI_SZ="$(wc -c < "$TMP/kernel_macos_universal.o" | tr -d ' ')"
echo "macOS Universal: obj=${UNI_SZ} B archs=$(lipo -archs "$TMP/kernel_macos_universal.o")"

echo "=== 3. Apple Mobile & Spatial SDKs (iOS, iOS Sim, watchOS, tvOS, visionOS) ==="
for entry in \
    "iphoneos:arm64:-mios-version-min=16.0:iOS_ARM64" \
    "iphonesimulator:arm64:-mios-simulator-version-min=16.0:iOS_Sim_ARM64" \
    "watchos:arm64_32:-mwatchos-version-min=9.0:watchOS_ARM64_32" \
    "appletvos:arm64:-mappletvos-version-min=16.0:tvOS_ARM64" \
    "xros:arm64:-mtargetos=xros1.0:visionOS_ARM64"; do
    IFS=':' read -r sdk arch minflag label <<< "$entry"
    SDK_PATH="$(xcrun --sdk "$sdk" --show-sdk-path)"
    xcrun --sdk "$sdk" clang -std=c11 -Os -arch "$arch" -isysroot "$SDK_PATH" \
        "$minflag" -c "$SRC" -o "$TMP/$label.o"
    ar rcs "$TMP/libphase_${label}.a" "$TMP/$label.o"
    SZ="$(wc -c < "$TMP/libphase_${label}.a" | tr -d ' ')"
    echo "${label}: lib=${SZ} B arch=$(lipo -archs "$TMP/libphase_${label}.a")"
done

echo "=== 4. Cross-OS Freestanding Objects (Linux, Windows, Android) ==="
for entry in \
    "x86_64-unknown-linux-gnu:linux_x86_64" \
    "aarch64-unknown-linux-gnu:linux_aarch64" \
    "x86_64-pc-windows-msvc:windows_x86_64" \
    "aarch64-linux-android24:android_aarch64" \
    "aarch64-none-elf:baremetal_aarch64" \
    "x86_64-linux-android24:android_x86_64" \
    "x86_64-none-elf:baremetal_x86_64" \
    "thumbv7em-none-eabihf:baremetal_cortex_m4f" \
    "aarch64-pc-windows-msvc:windows_aarch64" \
    "thumbv6m-none-eabi:baremetal_cortex_m0p" \
    "armv7-linux-androideabi24:android_armv7" \
    "aarch64-unknown-freebsd:freebsd_aarch64" \
    "x86_64-unknown-freebsd:freebsd_x86_64" \
    "wasm64-unknown-unknown:wasm64_freestanding"; do
    IFS=':' read -r triple label <<< "$entry"
    clang --target="$triple" -std=c11 -Os -ffreestanding -fno-stack-protector \
        -c "$SRC" -o "$TMP/$label.o"
    SZ="$(wc -c < "$TMP/$label.o" | tr -d ' ')"
    echo "${label}: obj=${SZ} B triple=${triple}"
done

echo "=== 5. WASM32 freestanding (live Node.js V8 parity) ==="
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

BUN_CHK="$(bun -e "
const fs = require('fs');
const bytes = fs.readFileSync('$TMP/phase_portable.wasm');
const mod = new WebAssembly.Module(bytes);
const inst = new WebAssembly.Instance(mod, {});
const chk = BigInt.asUintN(64, inst.exports.phase_portable_smoke_checksum(1024, 0));
console.log('0x' + chk.toString(16).padStart(16, '0'));
")"
echo "WASM32 (Bun JSC): bin=${WASM_SZ} B checksum=${BUN_CHK}"

if [ "$MACOS_CHK" != "$WASM_CHK" ] || [ "$MACOS_CHK" != "$BUN_CHK" ]; then
    echo "FAIL: checksum mismatch macOS=$MACOS_CHK vs Node=$WASM_CHK vs Bun=$BUN_CHK"
    exit 1
fi
echo "CROSS_TARGETS=23/23_PASS (live parity macOS==NodeV8==BunJSC=$MACOS_CHK; Universal+5 Apple SDKs+14 Cross-OS/baremetal objs incl. FreeBSD ARM64/x86_64 & WASM64+WASM32 ${WASM_SZ} B)"
