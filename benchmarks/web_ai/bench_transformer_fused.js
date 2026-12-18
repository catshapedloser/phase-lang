'use strict';

function runTransformerFused(x, gate, up, gamma, out, seqLen, dModel, layers) {
  const invD = Math.fround(1.0 / dModel);
  const eps = Math.fround(0.00001);
  const quarter = Math.fround(0.25);

  for (let layer = 0; layer < layers; layer++) {
    const lscale = Math.fround(1.0 + Math.fround(layer * Math.fround(0.01)));
    for (let row = 0; row < seqLen; row++) {
      const base = row * dModel;
      let ss = 0.0;
      for (let c = 0; c < dModel; c++) {
        const v = x[base + c];
        ss = Math.fround(ss + Math.fround(v * v));
      }
      const invRms = Math.fround(1.0 / Math.sqrt(Math.fround(Math.fround(ss * invD) + eps)));
      for (let c = 0; c < dModel; c++) {
        const xv = x[base + c];
        const xn = Math.fround(Math.fround(Math.fround(xv * invRms) * gamma[c]) * lscale);
        const g = Math.fround(gate[base + c] + Math.fround(xn * quarter));
        const ag = g >= 0.0 ? g : -g;
        const siluG = Math.fround(g / Math.fround(1.0 + ag));
        out[base + c] = Math.fround(xv + Math.fround(siluG * up[base + c]));
      }
    }
  }
}

function main() {
  const seqLen = 2048;
  const dModel = 1024;
  const total = seqLen * dModel;

  const x = new Float32Array(total);
  const gate = new Float32Array(total);
  const up = new Float32Array(total);
  const gamma = new Float32Array(dModel);
  const out = new Float32Array(total);

  for (let c = 0; c < dModel; c++) {
    gamma[c] = 0.8 + (c & 31) * 0.0125;
  }
  for (let i = 0; i < total; i++) {
    const k = i & 255;
    x[i] = (k - 128.0) * 0.015625;
    gate[i] = ((i & 127) - 64.0) * 0.015625;
    up[i] = ((i & 63) - 32.0) * 0.03125;
  }

  runTransformerFused(x, gate, up, gamma, out, seqLen, dModel, 16);

  let acc = 0.0;
  for (let i = 0; i < total; i += 64) {
    acc += out[i];
  }
  console.log(Math.trunc(acc * 1000.0).toString());
}

main();
