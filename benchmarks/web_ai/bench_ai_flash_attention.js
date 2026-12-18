'use strict';

function runFlashAttention(q, k, v, out, tileScores, nHeads, seqLen, headDim, bc) {
  const invSqrtD = Math.fround(1.0 / Math.sqrt(headDim));
  const negInf = -1000000000.0;

  for (let h = 0; h < nHeads; h++) {
    const headRowBase = h * seqLen;
    for (let qi = 0; qi < seqLen; qi++) {
      const qRow = headRowBase + qi;
      const qBase = qRow * headDim;
      const tsBase = qRow * bc;
      for (let d = 0; d < headDim; d++) {
        out[qBase + d] = 0.0;
      }
      let mI = negInf;
      let lI = 0.0;
      const causalLen = qi + 1;
      for (let kStart = 0; kStart < causalLen; kStart += bc) {
        let mTile = negInf;
        for (let t = 0; t < bc; t++) {
          const kj = kStart + t;
          if (kj < causalLen) {
            const kBase = (headRowBase + kj) * headDim;
            let dot = 0.0;
            for (let d = 0; d < headDim; d++) {
              dot = Math.fround(dot + Math.fround(q[qBase + d] * k[kBase + d]));
            }
            const s = Math.fround(dot * invSqrtD);
            tileScores[tsBase + t] = s;
            if (s > mTile) mTile = s;
          }
        }
        const mNew = mTile > mI ? mTile : mI;
        if (kStart > 0) {
          const alpha = Math.fround(Math.exp(mI - mNew));
          for (let d = 0; d < headDim; d++) {
            out[qBase + d] = Math.fround(out[qBase + d] * alpha);
          }
          lI = Math.fround(lI * alpha);
        }
        for (let t = 0; t < bc; t++) {
          const kj = kStart + t;
          if (kj < causalLen) {
            const p = Math.fround(Math.exp(tileScores[tsBase + t] - mNew));
            lI = Math.fround(lI + p);
            const vBase = (headRowBase + kj) * headDim;
            for (let d = 0; d < headDim; d++) {
              out[qBase + d] = Math.fround(out[qBase + d] + Math.fround(p * v[vBase + d]));
            }
          }
        }
        mI = mNew;
      }
      const invL = Math.fround(1.0 / lI);
      for (let d = 0; d < headDim; d++) {
        out[qBase + d] = Math.fround(out[qBase + d] * invL);
      }
    }
  }
}

function main() {
  const nHeads = 8;
  const seqLen = 512;
  const headDim = 64;
  const bc = 32;
  const totalRows = nHeads * seqLen;
  const total = totalRows * headDim;

  const q = new Float32Array(total);
  const k = new Float32Array(total);
  const v = new Float32Array(total);
  const out = new Float32Array(total);
  const tileScores = new Float32Array(totalRows * bc);

  for (let i = 0; i < total; i++) {
    const mix1 = ((i * 37 + (i >>> 5) * 17 + 13) & 255);
    const mix2 = ((i * 53 + (i >>> 6) * 29 + 7) & 255);
    const mix3 = ((i * 19 + (i >>> 4) * 11 + 23) & 127);
    q[i] = (mix1 - 128.0) * 0.015625;
    k[i] = (mix2 - 128.0) * 0.015625;
    v[i] = (mix3 - 64.0) * 0.03125;
  }

  runFlashAttention(q, k, v, out, tileScores, nHeads, seqLen, headDim, bc);

  let acc = 0.0;
  for (let i = 0; i < total; i += 32) {
    acc += out[i];
  }
  console.log(Math.trunc(acc * 1000.0).toString());
}

main();
