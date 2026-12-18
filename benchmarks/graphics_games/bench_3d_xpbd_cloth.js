'use strict';

const GRID_N = 64;
const N_VERTS = GRID_N * GRID_N;
const N_SUBSTEPS = 120;

function xpbdPredict(px, py, pz, ox, oy, oz, vx, vy, vz, invM, dt, wT) {
  for (let i = 0; i < N_VERTS; i++) {
    const curX = px[i];
    const curY = py[i];
    const curZ = pz[i];
    ox[i] = curX;
    oy[i] = curY;
    oz[i] = curZ;
    if (invM[i] > 0.0) {
      const fx = 0.65 * wT + 0.15 * curY;
      const fy = -9.81;
      const fz = 2.4 + 1.1 * wT + 0.25 * (curX - 0.5);
      const nvx = vx[i] + fx * dt;
      const nvy = vy[i] + fy * dt;
      const nvz = vz[i] + fz * dt;
      vx[i] = nvx;
      vy[i] = nvy;
      vz[i] = nvz;
      px[i] = curX + nvx * dt;
      py[i] = curY + nvy * dt;
      pz[i] = curZ + nvz * dt;
    }
  }
}

function solveCheckerboardRed(
  px, py, pz, nx, ny, nz, invM,
  spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend
) {
  for (let i = 0; i < N_VERTS; i++) {
    let x = px[i], y = py[i], z = pz[i];
    const wa = invM[i];
    const r = (i / GRID_N) | 0;
    const c = i % GRID_N;
    if (wa > 0.0 && ((r + c) & 1) === 0) {
      let sdx = 0.0, sdy = 0.0, sdz = 0.0, cnt = 0.0;
      let j, dx, dy, dz, dist, ca;
      if (c > 0) {
        j = i - 1; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (c < 63) {
        j = i + 1; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r > 0) {
        j = i - 64; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r < 63) {
        j = i + 64; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r > 0 && c > 0) {
        j = i - 65; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r > 0 && c < 63) {
        j = i - 63; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r < 63 && c > 0) {
        j = i + 63; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r < 63 && c < 63) {
        j = i + 65; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (c > 1) {
        j = i - 2; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (c < 62) {
        j = i + 2; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r > 1) {
        j = i - 128; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (r < 62) {
        j = i + 128; dx = x - px[j]; dy = y - py[j]; dz = z - pz[j];
        dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
      }
      if (cnt > 0.0) {
        const invCnt = 1.0 / cnt;
        x += sdx * invCnt;
        y += sdy * invCnt;
        z += sdz * invCnt;
      }
    }
    nx[i] = x;
    ny[i] = y;
    nz[i] = z;
  }
}

function solveCheckerboardBlackAndCollide(
  nx, ny, nz, px, py, pz, ox, oy, oz, vx, vy, vz, invM,
  spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend,
  sx, sy, sz, sr, sr2, invDtDamp
) {
  for (let i = 0; i < N_VERTS; i++) {
    let x = nx[i], y = ny[i], z = nz[i];
    const wa = invM[i];
    const r = (i / GRID_N) | 0;
    const c = i % GRID_N;
    if (wa > 0.0) {
      if (((r + c) & 1) === 1) {
        let sdx = 0.0, sdy = 0.0, sdz = 0.0, cnt = 0.0;
        let j, dx, dy, dz, dist, ca;
        if (c > 0) {
          j = i - 1; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (c < 63) {
          j = i + 1; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r > 0) {
          j = i - 64; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r < 63) {
          j = i + 64; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - spacing) / (wa + invM[j] + alphaStruct)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r > 0 && c > 0) {
          j = i - 65; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r > 0 && c < 63) {
          j = i - 63; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r < 63 && c > 0) {
          j = i + 63; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r < 63 && c < 63) {
          j = i + 65; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - diagRest) / (wa + invM[j] + alphaShear)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (c > 1) {
          j = i - 2; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (c < 62) {
          j = i + 2; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r > 1) {
          j = i - 128; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (r < 62) {
          j = i + 128; dx = x - nx[j]; dy = y - ny[j]; dz = z - nz[j];
          dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
          if (dist > 0.000000001) { ca = wa * (-(dist - bendRest) / (wa + invM[j] + alphaBend)) / dist; sdx += ca * dx; sdy += ca * dy; sdz += ca * dz; cnt += 1.0; }
        }
        if (cnt > 0.0) {
          const invCnt = 1.0 / cnt;
          x += sdx * invCnt;
          y += sdy * invCnt;
          z += sdz * invCnt;
        }
      }
      const cdx = x - sx, cdy = y - sy, cdz = z - sz;
      const d2 = cdx * cdx + cdy * cdy + cdz * cdz;
      if (d2 < sr2 && d2 > 0.000000000001) {
        const scale = sr / Math.sqrt(d2);
        x = sx + cdx * scale;
        y = sy + cdy * scale;
        z = sz + cdz * scale;
      }
      vx[i] = (x - ox[i]) * invDtDamp;
      vy[i] = (y - oy[i]) * invDtDamp;
      vz[i] = (z - oz[i]) * invDtDamp;
    }
    px[i] = x;
    py[i] = y;
    pz[i] = z;
  }
}

function main() {
  const spacing = 0.05;
  const diagRest = spacing * Math.sqrt(2.0);
  const bendRest = spacing * 2.0;
  const dt = 0.004;
  const invDtDamp = (1.0 / dt) * 0.996;
  const alphaStruct = 0.000001 / (dt * dt);
  const alphaShear = 0.000004 / (dt * dt);
  const alphaBend = 0.000016 / (dt * dt);
  const sx = 0.0, sy = 0.75, sz = 0.45, sr = 0.55, sr2 = sr * sr;

  const px = new Float64Array(N_VERTS);
  const py = new Float64Array(N_VERTS);
  const pz = new Float64Array(N_VERTS);
  const nx = new Float64Array(N_VERTS);
  const ny = new Float64Array(N_VERTS);
  const nz = new Float64Array(N_VERTS);
  const ox = new Float64Array(N_VERTS);
  const oy = new Float64Array(N_VERTS);
  const oz = new Float64Array(N_VERTS);
  const vx = new Float64Array(N_VERTS);
  const vy = new Float64Array(N_VERTS);
  const vz = new Float64Array(N_VERTS);
  const invM = new Float64Array(N_VERTS);

  for (let row = 0; row < GRID_N; row++) {
    for (let col = 0; col < GRID_N; col++) {
      const i = row * GRID_N + col;
      const x0 = (col - 31.5) * spacing;
      const y0 = 2.0 - row * spacing;
      px[i] = nx[i] = ox[i] = x0;
      py[i] = ny[i] = oy[i] = y0;
      invM[i] = (row === 0 && (col === 0 || col === GRID_N - 1)) ? 0.0 : 1.0;
    }
  }

  for (let step = 0; step < N_SUBSTEPS; step++) {
    const phaseT = (step % 40) * 0.05 - 1.0;
    const wT = 1.0 - phaseT * phaseT;
    xpbdPredict(px, py, pz, ox, oy, oz, vx, vy, vz, invM, dt, wT);
    solveCheckerboardRed(px, py, pz, nx, ny, nz, invM, spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend);
    solveCheckerboardBlackAndCollide(nx, ny, nz, px, py, pz, ox, oy, oz, vx, vy, vz, invM, spacing, diagRest, bendRest, alphaStruct, alphaShear, alphaBend, sx, sy, sz, sr, sr2, invDtDamp);
  }

  let sum = 0.0;
  for (let i = 0; i < N_VERTS; i++) {
    const w = 1.0 + (i % 7) * 0.125;
    sum += (px[i] * 1.1 + py[i] * 1.3 + pz[i] * 1.7) * w;
  }
  console.log(Math.trunc(sum * 1000.0));
}

main();
