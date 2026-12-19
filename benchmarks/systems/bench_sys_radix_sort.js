"use strict";

const N = 2000000;
const BUCKETS = 256;

function fillXorshift32(arr, seed) {
  let x = seed >>> 0;
  for (let i = 0; i < N; i++) {
    x = (x ^ ((x << 13) >>> 0)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ ((x << 5) >>> 0)) >>> 0;
    arr[i] = x;
  }
}

function radixPass(src, dst, counts, shift) {
  counts.fill(0);
  for (let i = 0; i < N; i++) {
    counts[(src[i] >>> shift) & 0xff]++;
  }
  let total = 0;
  for (let b = 0; b < BUCKETS; b++) {
    const c = counts[b];
    counts[b] = total;
    total += c;
  }
  for (let i = 0; i < N; i++) {
    const v = src[i];
    const bucket = (v >>> shift) & 0xff;
    const pos = counts[bucket];
    counts[bucket] = pos + 1;
    dst[pos] = v;
  }
}

function verifySorted(arr) {
  let ok = 1;
  let prev = arr[0];
  for (let i = 1; i < N; i++) {
    const cur = arr[i];
    if (cur < prev) {
      ok = 0;
    }
    prev = cur;
  }
  return ok;
}

function computeChecksum(arr) {
  let chk = 0;
  for (let i = 0; i < N; i += 1000) {
    chk = (chk * 31 + arr[i]) & 0x7fffffff;
  }
  chk = (chk * 31 + arr[0]) & 0x7fffffff;
  chk = (chk * 31 + arr[N - 1]) & 0x7fffffff;
  return chk;
}

const src = new Uint32Array(N);
const dst = new Uint32Array(N);
const counts = new Uint32Array(BUCKETS);

fillXorshift32(src, 0x12345678);

const t0 = performance.now();
radixPass(src, dst, counts, 0);
radixPass(dst, src, counts, 8);
radixPass(src, dst, counts, 16);
radixPass(dst, src, counts, 24);
const ms = performance.now() - t0;

const sorted = verifySorted(src);
const chk = computeChecksum(src);
console.log(`checksum=${chk} sorted=${sorted} ms=${ms.toFixed(3)}`);
