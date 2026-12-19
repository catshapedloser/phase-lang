"use strict";

const W = 256;
const H = 256;
const N = W * H;
const STEPS = 80;

function initMedium(c2) {
  for (let y = 0; y < H; y++) {
    const row = y * W;
    const dy = y - 128;
    const dy2 = dy * dy;
    const base = y < 88 ? 0.15 : (y < 176 ? 0.19 : 0.13);
    for (let x = 0; x < W; x++) {
      const dx = x - 128;
      const r2 = dx * dx + dy2;
      c2[row + x] = r2 <= 676 ? 0.22 : base;
    }
  }
}

function fdtdStep(uPrev, uCurr, uNext, c2) {
  for (let idx = 0; idx < N; idx++) {
    const y = idx >> 8;
    const x = idx & 255;
    if (y >= 1 && y < 255 && x >= 1 && x < 255) {
      const center = uCurr[idx];
      const lap = uCurr[idx - 1] + uCurr[idx + 1] + uCurr[idx - 256] + uCurr[idx + 256] - 4.0 * center;
      const damp = (y < 8 || y >= 248 || x < 8 || x >= 248) ? 0.996 : 1.0;
      uNext[idx] = damp * (2.0 * center - uPrev[idx] + c2[idx] * lap);
    } else {
      uNext[idx] = 0.0;
    }
  }
}

function checksumField(u) {
  let sum = 0n;
  for (let idx = 0; idx < N; idx++) {
    const q = BigInt(Math.trunc(u[idx] * 1000000.0));
    const w = BigInt((idx % 131) + 1);
    sum += q * w;
  }
  return sum;
}

const u0 = new Float64Array(N);
const u1 = new Float64Array(N);
const u2 = new Float64Array(N);
const c2 = new Float64Array(N);

initMedium(c2);

const src1 = 100 * W + 100;
const src2 = 100 * W + 156;

for (let t = 0; t < STEPS; t++) {
  const d = (t - 12.0) * 0.22;
  const a = d * d;
  const amp = (1.0 - 2.0 * a) / (1.0 + a * a * 2.5);
  const phase = t % 3;
  if (phase === 0) {
    u1[src1] += amp;
    u1[src2] += amp;
    fdtdStep(u0, u1, u2, c2);
  } else if (phase === 1) {
    u2[src1] += amp;
    u2[src2] += amp;
    fdtdStep(u1, u2, u0, c2);
  } else {
    u0[src1] += amp;
    u0[src2] += amp;
    fdtdStep(u2, u0, u1, c2);
  }
}

const last = (STEPS - 1) % 3;
const finalU = last === 0 ? u2 : (last === 1 ? u0 : u1);
console.log(checksumField(finalU).toString());
