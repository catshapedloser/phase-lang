'use strict';

const T_COUNT = 512;
const D_MODEL = 128;
const D_FF = 256;
const N_LAYERS = 2;

function bitnetFFNLayer(x, xNorm, hidden, gamma, wGate, wUp, wDown, scaleUp, scaleDown) {
  const invDModel = 1.0 / D_MODEL;
  for (let t = 0; t < T_COUNT; t++) {
    const tOff = t * D_MODEL;
    const hOff = t * D_FF;
    let ss = 0.0;
    for (let j = 0; j < D_MODEL; j++) {
      const v = x[tOff + j];
      ss += v * v;
    }
    const invRMS = 1.0 / Math.sqrt(ss * invDModel + 0.00001);
    for (let j = 0; j < D_MODEL; j++) {
      xNorm[tOff + j] = x[tOff + j] * invRMS * gamma[j];
    }
    for (let o = 0; o < D_FF; o++) {
      const wOff = o * D_MODEL;
      let accG = 0.0;
      let accU = 0.0;
      for (let k = 0; k < D_MODEL; k++) {
        const xk = xNorm[tOff + k];
        accG += xk * wGate[wOff + k];
        accU += xk * wUp[wOff + k];
      }
      const g = accG * scaleUp;
      const u = accU * scaleUp;
      const siluG = g / (1.0 + Math.exp(-g));
      hidden[hOff + o] = siluG * u;
    }
    for (let j = 0; j < D_MODEL; j++) {
      const wdOff = j * D_FF;
      let accD = 0.0;
      for (let o = 0; o < D_FF; o++) {
        accD += hidden[hOff + o] * wDown[wdOff + o];
      }
      x[tOff + j] += accD * scaleDown;
    }
  }
}

function main() {
  const x = new Float64Array(T_COUNT * D_MODEL);
  const xNorm = new Float64Array(T_COUNT * D_MODEL);
  const hidden = new Float64Array(T_COUNT * D_FF);
  const gamma = new Float64Array(D_MODEL);
  const wGate = new Int8Array(D_FF * D_MODEL);
  const wUp = new Int8Array(D_FF * D_MODEL);
  const wDown = new Int8Array(D_MODEL * D_FF);

  for (let i = 0; i < T_COUNT * D_MODEL; i++) {
    x[i] = (((i * 17 + 13) % 251) - 125.0) * 0.008;
  }
  for (let j = 0; j < D_MODEL; j++) {
    gamma[j] = 0.85 + (j % 31) * 0.01;
  }
  for (let o = 0; o < D_FF; o++) {
    for (let k = 0; k < D_MODEL; k++) {
      const vg = (o * 31 + k * 17 + (o % 7) * (k % 5) + 1) % 3;
      const vu = (o * 23 + k * 29 + (o % 11) * (k % 7) + 2) % 3;
      wGate[o * D_MODEL + k] = vg - 1;
      wUp[o * D_MODEL + k] = vu - 1;
    }
  }
  for (let j = 0; j < D_MODEL; j++) {
    for (let o = 0; o < D_FF; o++) {
      const vd = (j * 19 + o * 37 + (j % 13) * (o % 5)) % 3;
      wDown[j * D_FF + o] = vd - 1;
    }
  }

  const scaleUp = 1.0 / Math.sqrt(D_MODEL);
  const scaleDown = 1.0 / Math.sqrt(D_FF);

  for (let layer = 0; layer < N_LAYERS; layer++) {
    bitnetFFNLayer(x, xNorm, hidden, gamma, wGate, wUp, wDown, scaleUp, scaleDown);
  }

  let sum = 0.0;
  for (let i = 0; i < T_COUNT * D_MODEL; i++) {
    sum += x[i] * (1.0 + (i % 7) * 0.125);
  }
  console.log(Math.trunc(sum * 1000.0));
}

main();
