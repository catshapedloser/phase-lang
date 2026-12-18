// Valid TypeScript and Node.js ESM/CJS benchmark using Uint32Array and BigInt.
const N_KEYS = 2_000_000;
const SEED_U32 = 2_654_435_769 >>> 0;

/**
 * @param {Uint32Array} arr
 * @param {number} seed
 */
function fillXorshift32(arr, seed) {
  let state = seed >>> 0;
  for (let i = 0; i < arr.length; i++) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    arr[i] = state >>> 0;
  }
}

/**
 * @param {Uint32Array} src
 * @param {Uint32Array} dst
 * @param {Uint32Array} counts
 * @param {number} shift
 */
function radixPass(src, dst, counts, shift) {
  counts.fill(0);
  const n = src.length;
  for (let i = 0; i < n; i++) {
    counts[(src[i] >>> shift) & 255]++;
  }
  let total = 0;
  for (let b = 0; b < 256; b++) {
    const c = counts[b];
    counts[b] = total;
    total += c;
  }
  for (let i = 0; i < n; i++) {
    const v = src[i];
    const bucket = (v >>> shift) & 255;
    const pos = counts[bucket];
    counts[bucket] = pos + 1;
    dst[pos] = v;
  }
}

/**
 * @param {Uint32Array} arr
 * @returns {number}
 */
function verifySorted(arr) {
  let ok = 1;
  let prev = 0;
  for (let i = 0; i < arr.length; i++) {
    const cur = arr[i];
    if (i > 0 && cur < prev) {
      ok = 0;
    }
    prev = cur;
  }
  return ok;
}

/**
 * @param {Uint32Array} arr
 * @returns {bigint}
 */
function weightedChecksum(arr) {
  let acc = 0n;
  for (let i = 0; i < arr.length; i++) {
    acc = BigInt.asUintN(64, acc + BigInt(i + 1) * BigInt(arr[i]));
  }
  return BigInt.asIntN(64, acc);
}

const src = new Uint32Array(N_KEYS);
const dst = new Uint32Array(N_KEYS);
const counts = new Uint32Array(256);

fillXorshift32(src, SEED_U32);

radixPass(src, dst, counts, 0);
radixPass(dst, src, counts, 8);
radixPass(src, dst, counts, 16);
radixPass(dst, src, counts, 24);

const sorted = verifySorted(src);
const checksum = weightedChecksum(src);

console.log(`sorted=${sorted}\n${checksum.toString()}`);
