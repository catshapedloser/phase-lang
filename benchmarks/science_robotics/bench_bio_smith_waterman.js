"use strict";

const N_PAIRS = 2048;
const SEQ_LEN = 128;
const ROW_LEN = 129;
const DP_STRIDE = 258;

function alignPair(queries, refs, dpBuf, seqBase, dpBase) {
  for (let j = 0; j < ROW_LEN; j++) {
    dpBuf[dpBase + j] = 0;
    dpBuf[dpBase + ROW_LEN + j] = 0;
  }

  let best = 0;
  for (let i = 0; i < SEQ_LEN; i++) {
    const qb = queries[seqBase + i];
    const prevBase = dpBase + ((i & 1) === 0 ? 0 : ROW_LEN);
    const currBase = dpBase + ((i & 1) === 0 ? ROW_LEN : 0);
    dpBuf[currBase] = 0;
    let left = 0;

    for (let j = 0; j < SEQ_LEN; j++) {
      const sub = qb === refs[seqBase + j] ? 2 : -1;
      const diag = dpBuf[prevBase + j] + sub;
      const up = dpBuf[prevBase + j + 1] - 2;
      const lf = left - 2;

      let val = 0;
      if (diag > val) val = diag;
      if (up > val) val = up;
      if (lf > val) val = lf;

      dpBuf[currBase + j + 1] = val;
      left = val;
      if (val > best) best = val;
    }
  }
  return best;
}

function main() {
  const totalBases = N_PAIRS * SEQ_LEN;
  const dpTotal = N_PAIRS * DP_STRIDE;

  const queries = new Uint8Array(totalBases);
  const refs = new Uint8Array(totalBases);
  const dpBuf = new Int32Array(dpTotal);
  const bestScores = new Int32Array(N_PAIRS);

  let s = 305419896;
  for (let i = 0; i < totalBases; i++) {
    s = (s * 1664525 + 1013904223) % 4294967296;
    queries[i] = (s >>> 24) & 3;
  }
  for (let i = 0; i < totalBases; i++) {
    s = (s * 1664525 + 1013904223) % 4294967296;
    refs[i] = (s >>> 24) & 3;
  }

  for (let p = 0; p < N_PAIRS; p++) {
    bestScores[p] = alignPair(queries, refs, dpBuf, p * SEQ_LEN, p * DP_STRIDE);
  }

  let checksum = 0;
  for (let p = 0; p < N_PAIRS; p++) {
    checksum += bestScores[p] * (p + 1);
  }

  console.log(checksum);
}

main();
