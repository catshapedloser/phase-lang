'use strict';

const N_ENTITIES = 8192;
const GRID_DIM = 32;
const N_CELLS = 1024;
const N_TICKS = 60;

function buildGrid(px, py, cellCount, cellOffset, cellCursor, entityCell, sortedIds) {
  cellCount.fill(0);

  for (let i = 0; i < N_ENTITIES; i++) {
    let cx = Math.trunc(px[i] * 0.03125);
    if (cx < 0) cx = 0;
    if (cx > 31) cx = 31;
    let cy = Math.trunc(py[i] * 0.03125);
    if (cy < 0) cy = 0;
    if (cy > 31) cy = 31;
    const cid = cy * 32 + cx;
    entityCell[i] = cid;
    cellCount[cid]++;
  }

  let acc = 0;
  for (let c = 0; c < N_CELLS; c++) {
    cellOffset[c] = acc;
    cellCursor[c] = acc;
    acc += cellCount[c];
  }
  cellOffset[N_CELLS] = acc;

  for (let i = 0; i < N_ENTITIES; i++) {
    const cid = entityCell[i];
    const dst = cellCursor[cid]++;
    sortedIds[dst] = i;
  }
}

function boidsStep(px, py, vx, vy, nx, ny, nvx, nvy, cellOffset, sortedIds) {
  const dt = 1.0 / 60.0;
  const rSep2 = 144.0;
  const rPerc2 = 1024.0;
  const maxSpeed = 140.0;
  const minSpeed = 20.0;
  const maxSpeed2 = 19600.0;
  const minSpeed2 = 400.0;

  for (let i = 0; i < N_ENTITIES; i++) {
    const x = px[i];
    const y = py[i];
    const vxI = vx[i];
    const vyI = vy[i];

    let cx = Math.trunc(x * 0.03125);
    if (cx < 0) cx = 0;
    if (cx > 31) cx = 31;
    let cy = Math.trunc(y * 0.03125);
    if (cy < 0) cy = 0;
    if (cy > 31) cy = 31;

    let sepX = 0.0, sepY = 0.0, sepCnt = 0.0;
    let aliX = 0.0, aliY = 0.0, cohX = 0.0, cohY = 0.0, cnt = 0.0;

    for (let dyC = 0; dyC < 3; dyC++) {
      const nyC = (cy + dyC + 31) % 32;
      const rowOff = nyC * GRID_DIM;
      for (let dxC = 0; dxC < 3; dxC++) {
        const nxC = (cx + dxC + 31) % 32;
        const nc = rowOff + nxC;
        const start = cellOffset[nc];
        const end = cellOffset[nc + 1];
        for (let k = start; k < end; k++) {
          const j = sortedIds[k];
          if (j !== i) {
            let dx = px[j] - x;
            let dy = py[j] - y;
            if (dx > 512.0) {
              dx -= 1024.0;
            } else if (dx < -512.0) {
              dx += 1024.0;
            }
            if (dy > 512.0) {
              dy -= 1024.0;
            } else if (dy < -512.0) {
              dy += 1024.0;
            }
            const d2 = dx * dx + dy * dy;
            if (d2 < rPerc2 && d2 > 0.0001) {
              if (d2 < rSep2) {
                const invD2 = 1.0 / d2;
                sepX -= dx * invD2;
                sepY -= dy * invD2;
                sepCnt += 1.0;
              }
              aliX += vx[j];
              aliY += vy[j];
              cohX += dx;
              cohY += dy;
              cnt += 1.0;
            }
          }
        }
      }
    }

    let fx = 0.0, fy = 0.0;
    if (sepCnt > 0.0) {
      const invS = 1.0 / sepCnt;
      fx += sepX * invS * 48.0;
      fy += sepY * invS * 48.0;
    }
    if (cnt > 0.0) {
      const invC = 1.0 / cnt;
      fx += (aliX * invC - vxI) * 0.85;
      fy += (aliY * invC - vyI) * 0.85;
      fx += cohX * invC * 0.45;
      fy += cohY * invC * 0.45;
    }

    let nvxI = vxI + fx * dt;
    let nvyI = vyI + fy * dt;
    const sp2 = nvxI * nvxI + nvyI * nvyI;
    if (sp2 > maxSpeed2) {
      const scale = maxSpeed / Math.sqrt(sp2);
      nvxI *= scale;
      nvyI *= scale;
    } else if (sp2 < minSpeed2 && sp2 > 0.000001) {
      const scale = minSpeed / Math.sqrt(sp2);
      nvxI *= scale;
      nvyI *= scale;
    }

    let nxI = x + nvxI * dt;
    let nyI = y + nvyI * dt;
    if (nxI >= 1024.0) {
      nxI -= 1024.0;
    } else if (nxI < 0.0) {
      nxI += 1024.0;
    }
    if (nyI >= 1024.0) {
      nyI -= 1024.0;
    } else if (nyI < 0.0) {
      nyI += 1024.0;
    }

    nx[i] = nxI;
    ny[i] = nyI;
    nvx[i] = nvxI;
    nvy[i] = nvyI;
  }
}

function main() {
  const px = new Float64Array(N_ENTITIES);
  const py = new Float64Array(N_ENTITIES);
  const vx = new Float64Array(N_ENTITIES);
  const vy = new Float64Array(N_ENTITIES);
  const nx = new Float64Array(N_ENTITIES);
  const ny = new Float64Array(N_ENTITIES);
  const nvx = new Float64Array(N_ENTITIES);
  const nvy = new Float64Array(N_ENTITIES);

  const cellCount = new Int32Array(N_CELLS);
  const cellOffset = new Int32Array(N_CELLS + 1);
  const cellCursor = new Int32Array(N_CELLS);
  const entityCell = new Int32Array(N_ENTITIES);
  const sortedIds = new Int32Array(N_ENTITIES);

  let s = 305419896;
  for (let i = 0; i < N_ENTITIES; i++) {
    s = (s * 1664525 + 1013904223) % 4294967296;
    const x0 = (s % 1024000) * 0.001;
    s = (s * 1664525 + 1013904223) % 4294967296;
    const y0 = (s % 1024000) * 0.001;
    s = (s * 1664525 + 1013904223) % 4294967296;
    const vx0 = (s % 200000) * 0.001 - 100.0;
    s = (s * 1664525 + 1013904223) % 4294967296;
    const vy0 = (s % 200000) * 0.001 - 100.0;
    px[i] = x0; py[i] = y0; vx[i] = vx0; vy[i] = vy0;
    nx[i] = x0; ny[i] = y0; nvx[i] = vx0; nvy[i] = vy0;
  }

  for (let step = 0; step < N_TICKS; step++) {
    if (step % 2 === 0) {
      buildGrid(px, py, cellCount, cellOffset, cellCursor, entityCell, sortedIds);
      boidsStep(px, py, vx, vy, nx, ny, nvx, nvy, cellOffset, sortedIds);
    } else {
      buildGrid(nx, ny, cellCount, cellOffset, cellCursor, entityCell, sortedIds);
      boidsStep(nx, ny, nvx, nvy, px, py, vx, vy, cellOffset, sortedIds);
    }
  }

  let sum = 0.0;
  for (let i = 0; i < N_ENTITIES; i++) {
    const w = 1.0 + (i % 13) * 0.0625;
    sum += (px[i] * 0.13 + py[i] * 0.17 + vx[i] * 0.23 + vy[i] * 0.29) * w;
  }
  console.log(Math.trunc(sum * 100.0));
}

main();
