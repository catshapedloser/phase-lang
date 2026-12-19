#!/usr/bin/env python3
"""
Phase Language - Wave 41 Cross-Platform Target Build & Smoke Harness

Builds runtime/phase_portable_kernel.c across all live toolchains on the host:
  - macos-arm64       (native compile + execute + checksum + timing)
  - ios-arm64         (iPhoneOS SDK cross-compile object size check)
  - ios-sim-arm64     (iPhoneSimulator SDK cross-compile object size check)
  - wasm32-standalone (freestanding -Oz/-O3 .wasm executed live in Node.js and Bun)
"""

import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNEL_C = os.path.join(REPO_ROOT, "runtime", "phase_portable_kernel.c")
KERNEL_H = os.path.join(REPO_ROOT, "runtime", "phase_portable_kernel.h")
WASM_HARNESS = os.path.join(REPO_ROOT, "targets", "test_wasm_host.mjs")

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr}")
    return p.stdout.strip()

def sdk_path(sdk_name):
    try:
        return run(["xcrun", "--show-sdk-path", "--sdk", sdk_name])
    except Exception:
        return None

def main():
    count = 1024
    iters = 2000
    print("=== Phase Wave 41 Cross-Platform Build & Smoke Verification ===")

    with tempfile.TemporaryDirectory(prefix="phase_xbuild_") as tmp:
        # 1. Native macOS ARM64 driver
        driver_c = os.path.join(tmp, "native_driver.c")
        with open(driver_c, "w") as f:
            f.write(f"""
#define _POSIX_C_SOURCE 200809L
#include "{KERNEL_H}"
#include <inttypes.h>
#include <stdio.h>
#include <time.h>

static uint64_t now_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}}

int main(void) {{
    uint64_t cs = phase_portable_smoke_checksum({count}u, 0);
    uint64_t t0 = now_ns();
    for (int i = 0; i < {iters}; ++i) {{
        cs = phase_portable_smoke_checksum({count}u, 0);
    }}
    double ms = (double)(now_ns() - t0) / 1e6;
    printf("ms=%.3f checksum=0x%016" PRIx64 "\\n", ms, cs);
    return 0;
}}
""")
        native_bin = os.path.join(tmp, "phase_native")
        run(["clang", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", KERNEL_C, driver_c, "-o", native_bin])
        native_out = run([native_bin])
        native_size = os.path.getsize(native_bin)
        checksum = ""
        for tok in native_out.split():
            if tok.startswith("checksum="):
                checksum = tok.split("=", 1)[1]
        print(f"[PASS] macos-arm64 (native): bin={native_size}B | {native_out} | iters={iters} count={count}")

        # 2. iOS ARM64 device cross-compile
        ios_sdk = sdk_path("iphoneos")
        if ios_sdk:
            ios_obj = os.path.join(tmp, "phase_kernel_ios_arm64.o")
            run([
                "clang", "-O3", "-Oz", "-std=c11", "-ffreestanding",
                "-Wall", "-Wextra", "-Werror",
                "-arch", "arm64", "-isysroot", ios_sdk,
                "-mios-version-min=16.0",
                "-c", KERNEL_C, "-o", ios_obj
            ])
            print(f"[PASS] ios-arm64 (iPhoneOS SDK cross-compile): obj={os.path.getsize(ios_obj)}B (not executed on physical iPhone)")
        else:
            print("[SKIP] ios-arm64: iPhoneOS SDK missing")

        # 3. iOS Simulator ARM64 cross-compile
        sim_sdk = sdk_path("iphonesimulator")
        if sim_sdk:
            sim_obj = os.path.join(tmp, "phase_kernel_ios_sim_arm64.o")
            run([
                "clang", "-O3", "-Oz", "-std=c11", "-ffreestanding",
                "-Wall", "-Wextra", "-Werror",
                "-arch", "arm64", "-isysroot", sim_sdk,
                "-mios-simulator-version-min=16.0",
                "-c", KERNEL_C, "-o", sim_obj
            ])
            print(f"[PASS] ios-sim-arm64 (iPhoneSimulator SDK cross-compile): obj={os.path.getsize(sim_obj)}B (not booted in Simulator)")
        else:
            print("[SKIP] ios-sim-arm64: iPhoneSimulator SDK missing")

        # 4. WASM32 standalone (-Oz freestanding + wasm-ld --strip-all)
        wasm_obj_oz = os.path.join(tmp, "phase_kernel_oz.o")
        wasm_bin_oz = os.path.join(tmp, "phase_kernel_oz.wasm")
        run([
            "clang", "--target=wasm32-unknown-unknown", "-Oz", "-std=c11",
            "-ffreestanding", "-fno-builtin", "-Wall", "-Wextra", "-Werror",
            "-c", KERNEL_C, "-o", wasm_obj_oz
        ])
        run([
            "wasm-ld", "--no-entry", "--export-dynamic", "--strip-all",
            "--initial-memory=131072", "-o", wasm_bin_oz, wasm_obj_oz
        ])
        oz_size = os.path.getsize(wasm_bin_oz)

        # Also build -O3 for peak runtime speed comparison
        wasm_obj_o3 = os.path.join(tmp, "phase_kernel_o3.o")
        wasm_bin_o3 = os.path.join(tmp, "phase_kernel_o3.wasm")
        run([
            "clang", "--target=wasm32-unknown-unknown", "-O3", "-std=c11",
            "-ffreestanding", "-fno-builtin", "-Wall", "-Wextra", "-Werror",
            "-c", KERNEL_C, "-o", wasm_obj_o3
        ])
        run([
            "wasm-ld", "--no-entry", "--export-dynamic", "--strip-all",
            "--initial-memory=131072", "-o", wasm_bin_o3, wasm_obj_o3
        ])
        o3_size = os.path.getsize(wasm_bin_o3)
        print(f"[PASS] wasm32-standalone build: -Oz={oz_size}B | -O3={o3_size}B")

        # Execute live inside Node.js and Bun with exact checksum assertion vs macos-arm64!
        for rt in ["node", "bun"]:
            try:
                out_o3 = run([rt, WASM_HARNESS, wasm_bin_o3, checksum, str(count), str(iters)])
                out_oz = run([rt, WASM_HARNESS, wasm_bin_oz, checksum, str(count), str(iters)])
                print(f"[PASS] wasm32-live ({rt} -O3): {out_o3}")
                print(f"[PASS] wasm32-live ({rt} -Oz): {out_oz}")
            except Exception as e:
                print(f"[FAIL] wasm32-live ({rt}): {e}")
                sys.exit(1)

    print("ALL CROSS-PLATFORM TARGET CHECKS PASSED")

if __name__ == "__main__":
    main()
