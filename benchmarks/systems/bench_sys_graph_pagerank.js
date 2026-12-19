"use strict";

const V = 65536;
const D = 12;
const E = V * D;
const ITERS = 30;

function buildCsr(rowPtr, colIdx) {
  for (let v = 0; v < V; v++) {
    const base = v * D;
    rowPtr[v] = base;
    for (let k = 0; k < D; k++) {
      colIdx[base + k] = (v * 2654435761 + k * 40503) & 65535;
    }
  }
  rowPtr[V] = E;
}

function pagerankStep(rank, nextRank, rowPtr, colIdx) {
  const damp = 0.85;
  const base = 0.15 / 65536.0;
  const invDeg = 1.0 / 12.0;

  for (let v = 0; v < V; v++) {
    const start = rowPtr[v];
    const end = rowPtr[v + 1];
    let sum = 0.0;
    for (let e = start; e < end; e++) {
      const u = colIdx[e];
      sum = sum + rank[u] * invDeg;
    }
    nextRank[v] = base + damp * sum;
  }
}

const rowPtr = new Int32Array(V + 1);
const colIdx = new Int32Array(E);
const rank = new Float64Array(V);
const nextRank = new Float64Array(V);

buildCsr(rowPtr, colIdx);

for (let v = 0; v < V; v++) {
  const r0 = (1.0 + (v % 31) * 0.125) / 65536.0;
  rank[v] = r0;
  nextRank[v] = r0;
}

for (let iter = 0; iter < ITERS; iter++) {
  if ((iter & 1) === 0) {
    pagerankStep(rank, nextRank, rowPtr, colIdx);
  } else {
    pagerankStep(nextRank, rank, rowPtr, colIdx);
  }
}

let checksum = 0.0;
for (let v = 0; v < V; v++) {
  const w = (v % 97) + 1;
  checksum = checksum + rank[v] * w * 1000000.0;
}
console.log(Math.trunc(checksum));
