import fs from "node:fs";

const wasmPath = process.argv[2];
const expectedHex = process.argv[3] || "";
const count = Number(process.argv[4] || 1024);
const iters = Number(process.argv[5] || 2000);

const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const exports = instance.exports;

const fn = exports.phase_portable_smoke_checksum;
if (typeof fn !== "function") {
  throw new Error("Missing export phase_portable_smoke_checksum");
}

// Warmup
let checksum = BigInt.asUintN(64, fn(count, 0));

const t0 = performance.now();
for (let i = 0; i < iters; i++) {
  checksum = BigInt.asUintN(64, fn(count, 0));
}
const ms = performance.now() - t0;
const hex = "0x" + checksum.toString(16).padStart(16, "0");
const runtime = typeof Bun !== "undefined" ? "Bun" : "NodeJS";

console.log(
  `runtime=${runtime} wasm_bytes=${wasmBytes.length} iters=${iters} count=${count} ms=${ms.toFixed(3)} checksum=${hex}`
);

if (expectedHex && hex !== expectedHex) {
  throw new Error(`CHECKSUM MISMATCH: got ${hex}, expected ${expectedHex}`);
}
