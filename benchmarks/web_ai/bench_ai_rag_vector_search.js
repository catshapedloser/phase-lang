"use strict";

const N_DOCS = 32768;
const DIM = 64;
const N_QUERIES = 16;

function buildCorpus(docs, docNorms, queries) {
  for (let i = 0; i < N_DOCS; i++) {
    const base = i * DIM;
    let ss = 0.0;
    const im97 = i % 97;
    for (let d = 0; d < DIM; d++) {
      const dm13 = d % 13;
      const h = (i * 131 + d * 17 + im97 * dm13 + 7) % 251;
      const val = (h - 125.0) * 0.008;
      docs[base + d] = val;
      ss += val * val;
    }
    docNorms[i] = Math.sqrt(ss);
  }

  for (let q = 0; q < N_QUERIES; q++) {
    const qBase = q * DIM;
    const qm7 = q % 7;
    for (let d = 0; d < DIM; d++) {
      const dm19 = d % 19;
      const hq = (q * 193 + d * 29 + qm7 * dm19 + 11) % 251;
      queries[qBase + d] = (hq - 125.0) * 0.008;
    }
  }
}

function ragCosineScore(docs, docNorms, queries, scores, q, qNorm) {
  const qBase = q * DIM;
  for (let i = 0; i < N_DOCS; i++) {
    const docBase = i * DIM;
    let dot = 0.0;
    for (let d = 0; d < DIM; d++) {
      dot += docs[docBase + d] * queries[qBase + d];
    }
    scores[i] = dot / (docNorms[i] * qNorm);
  }
}

function main() {
  const docs = new Float64Array(N_DOCS * DIM);
  const docNorms = new Float64Array(N_DOCS);
  const queries = new Float64Array(N_QUERIES * DIM);
  const scores = new Float64Array(N_DOCS);

  buildCorpus(docs, docNorms, queries);

  let checksum = 0;
  for (let q = 0; q < N_QUERIES; q++) {
    const qBase = q * DIM;
    let qSS = 0.0;
    for (let d = 0; d < DIM; d++) {
      const qv = queries[qBase + d];
      qSS += qv * qv;
    }
    const qNorm = Math.sqrt(qSS);

    ragCosineScore(docs, docNorms, queries, scores, q, qNorm);

    let bestIdx = 0;
    let bestScore = scores[0];
    let sumScores = 0.0;
    for (let i = 0; i < N_DOCS; i++) {
      const sc = scores[i];
      sumScores += sc;
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }
    const qBest = Math.trunc(bestScore * 1000000.0);
    const meanScore = sumScores / 32768.0;
    const qMean = Math.trunc(meanScore * 1000000.0);
    checksum += bestIdx * 1000003 + qBest + qMean;
  }

  console.log(checksum.toString());
}

main();
