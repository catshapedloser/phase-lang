"use strict";

const SEQ = 128;
const D_MODEL = 256;
const N_HEADS = 8;
const HEAD_DIM = 32;
const HALF_DIM = 16;
const D_FF = 512;
const N_LAYERS = 2;
const LN_10000 = 9.210340371976184;

function qkvProjPhase(x, xNorm, q, k, v, wNormAttn, wq, wk, wv) {
  const invDModel = 1.0 / 256.0;
  for (let t = 0; t < SEQ; t++) {
    const tOff = t * D_MODEL;
    let ss = 0.0;
    for (let j = 0; j < D_MODEL; j++) {
      const xv = x[tOff + j];
      ss += xv * xv;
    }
    const invRMS = 1.0 / Math.sqrt(ss * invDModel + 0.00001);
    for (let j = 0; j < D_MODEL; j++) {
      xNorm[tOff + j] = x[tOff + j] * invRMS * wNormAttn[j];
    }
    for (let o = 0; o < D_MODEL; o++) {
      const wOff = o * D_MODEL;
      let accQ = 0.0;
      let accK = 0.0;
      let accV = 0.0;
      for (let j = 0; j < D_MODEL; j++) {
        const xj = xNorm[tOff + j];
        accQ += xj * wq[wOff + j];
        accK += xj * wk[wOff + j];
        accV += xj * wv[wOff + j];
      }
      q[tOff + o] = accQ;
      k[tOff + o] = accK;
      v[tOff + o] = accV;
    }
  }
}

function ropePhase(q, k, ropeCos, ropeSin) {
  for (let t = 0; t < SEQ; t++) {
    const tOff = t * D_MODEL;
    const rOff = t * HALF_DIM;
    for (let h = 0; h < N_HEADS; h++) {
      const base = tOff + h * HEAD_DIM;
      for (let p = 0; p < HALF_DIM; p++) {
        const c = ropeCos[rOff + p];
        const s = ropeSin[rOff + p];
        const idx0 = base + p * 2;
        const idx1 = idx0 + 1;
        const q0 = q[idx0];
        const q1 = q[idx1];
        q[idx0] = q0 * c - q1 * s;
        q[idx1] = q0 * s + q1 * c;
        const k0 = k[idx0];
        const k1 = k[idx1];
        k[idx0] = k0 * c - k1 * s;
        k[idx1] = k0 * s + k1 * c;
      }
    }
  }
}

function attentionPhase(q, k, v, attnOut, scaleAttn) {
  for (let th = 0; th < SEQ * N_HEADS; th++) {
    const t = (th / N_HEADS) | 0;
    const h = th % N_HEADS;
    const hOff = h * HEAD_DIM;
    const outBase = th * HEAD_DIM;
    const qBase = t * D_MODEL + hOff;
    for (let d = 0; d < HEAD_DIM; d++) {
      attnOut[outBase + d] = 0.0;
    }
    let m = -1.0e30;
    let l = 0.0;
    const sEnd = t + 1;
    for (let s = 0; s < sEnd; s++) {
      const kBase = s * D_MODEL + hOff;
      let dot = 0.0;
      for (let d = 0; d < HEAD_DIM; d++) {
        dot += q[qBase + d] * k[kBase + d];
      }
      const score = dot * scaleAttn;
      if (score > m) {
        const alpha = Math.exp(m - score);
        l = l * alpha + 1.0;
        for (let d = 0; d < HEAD_DIM; d++) {
          attnOut[outBase + d] = attnOut[outBase + d] * alpha + v[kBase + d];
        }
        m = score;
      } else {
        const w = Math.exp(score - m);
        l += w;
        for (let d = 0; d < HEAD_DIM; d++) {
          attnOut[outBase + d] += w * v[kBase + d];
        }
      }
    }
    const invL = 1.0 / l;
    for (let d = 0; d < HEAD_DIM; d++) {
      attnOut[outBase + d] *= invL;
    }
  }
}

function outProjFFNPhase(x, xNorm, attnOut, hidden, wo, wNormFFN, wGate, wUp, wDown) {
  const invDModel = 1.0 / 256.0;
  for (let t = 0; t < SEQ; t++) {
    const tOff = t * D_MODEL;
    const hOff = t * D_FF;
    for (let o = 0; o < D_MODEL; o++) {
      const wOff = o * D_MODEL;
      let accO = 0.0;
      for (let j = 0; j < D_MODEL; j++) {
        accO += attnOut[tOff + j] * wo[wOff + j];
      }
      x[tOff + o] += accO;
    }
    let ss = 0.0;
    for (let j = 0; j < D_MODEL; j++) {
      const xv = x[tOff + j];
      ss += xv * xv;
    }
    const invRMS = 1.0 / Math.sqrt(ss * invDModel + 0.00001);
    for (let j = 0; j < D_MODEL; j++) {
      xNorm[tOff + j] = x[tOff + j] * invRMS * wNormFFN[j];
    }
    for (let o = 0; o < D_FF; o++) {
      const wOff = o * D_MODEL;
      let accG = 0.0;
      let accU = 0.0;
      for (let j = 0; j < D_MODEL; j++) {
        const xj = xNorm[tOff + j];
        accG += xj * wGate[wOff + j];
        accU += xj * wUp[wOff + j];
      }
      const siluG = accG / (1.0 + Math.exp(-accG));
      hidden[hOff + o] = siluG * accU;
    }
    for (let o = 0; o < D_MODEL; o++) {
      const wOff = o * D_FF;
      let accD = 0.0;
      for (let j = 0; j < D_FF; j++) {
        accD += hidden[hOff + j] * wDown[wOff + j];
      }
      x[tOff + o] += accD;
    }
  }
}

function main() {
  const x = new Float64Array(SEQ * D_MODEL);
  const xNorm = new Float64Array(SEQ * D_MODEL);
  const q = new Float64Array(SEQ * D_MODEL);
  const k = new Float64Array(SEQ * D_MODEL);
  const v = new Float64Array(SEQ * D_MODEL);
  const attnOut = new Float64Array(SEQ * D_MODEL);
  const hidden = new Float64Array(SEQ * D_FF);

  const wNormAttn = new Float64Array(D_MODEL);
  const wNormFFN = new Float64Array(D_MODEL);
  const wq = new Float64Array(D_MODEL * D_MODEL);
  const wk = new Float64Array(D_MODEL * D_MODEL);
  const wv = new Float64Array(D_MODEL * D_MODEL);
  const wo = new Float64Array(D_MODEL * D_MODEL);
  const wGate = new Float64Array(D_FF * D_MODEL);
  const wUp = new Float64Array(D_FF * D_MODEL);
  const wDown = new Float64Array(D_MODEL * D_FF);
  const ropeCos = new Float64Array(SEQ * HALF_DIM);
  const ropeSin = new Float64Array(SEQ * HALF_DIM);

  for (let i = 0; i < SEQ * D_MODEL; i++) {
    x[i] = (((i * 17 + 13) % 251) - 125.0) * 0.008;
  }
  for (let d = 0; d < D_MODEL; d++) {
    wNormAttn[d] = 0.9 + (d % 23) * 0.01;
    wNormFFN[d] = 0.85 + (d % 29) * 0.01;
  }
  for (let o = 0; o < D_MODEL; o++) {
    for (let j = 0; j < D_MODEL; j++) {
      const idx = o * D_MODEL + j;
      wq[idx] = (((o * 13 + j * 7 + 3) % 31) - 15.0) * 0.004;
      wk[idx] = (((o * 11 + j * 19 + 5) % 31) - 15.0) * 0.004;
      wv[idx] = (((o * 23 + j * 5 + 7) % 31) - 15.0) * 0.004;
      wo[idx] = (((o * 29 + j * 17 + 11) % 31) - 15.0) * 0.004;
    }
  }
  for (let o = 0; o < D_FF; o++) {
    for (let j = 0; j < D_MODEL; j++) {
      const idx = o * D_MODEL + j;
      wGate[idx] = (((o * 31 + j * 13 + 1) % 31) - 15.0) * 0.004;
      wUp[idx] = (((o * 17 + j * 29 + 2) % 31) - 15.0) * 0.004;
    }
  }
  for (let o = 0; o < D_MODEL; o++) {
    for (let j = 0; j < D_FF; j++) {
      const idx = o * D_FF + j;
      wDown[idx] = (((o * 19 + j * 37 + 4) % 31) - 15.0) * 0.0028;
    }
  }
  for (let t = 0; t < SEQ; t++) {
    for (let p = 0; p < HALF_DIM; p++) {
      const freq = Math.exp(-((2.0 * p) / 32.0) * LN_10000);
      const angle = t * freq;
      ropeCos[t * HALF_DIM + p] = Math.cos(angle);
      ropeSin[t * HALF_DIM + p] = Math.sin(angle);
    }
  }

  const scaleAttn = 1.0 / Math.sqrt(32.0);
  for (let layer = 0; layer < N_LAYERS; layer++) {
    qkvProjPhase(x, xNorm, q, k, v, wNormAttn, wq, wk, wv);
    ropePhase(q, k, ropeCos, ropeSin);
    attentionPhase(q, k, v, attnOut, scaleAttn);
    outProjFFNPhase(x, xNorm, attnOut, hidden, wo, wNormFFN, wGate, wUp, wDown);
  }

  let sum = 0.0;
  for (let i = 0; i < SEQ * D_MODEL; i++) {
    sum += x[i] * (1.0 + (i % 7) * 0.125);
  }
  console.log(Math.trunc(sum * 1000.0));
}

main();
