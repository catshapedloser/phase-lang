"use strict";
const f = Math.fround;
const w = 1280, h = 720;
const pMinX = new Float32Array(256), pMinY = new Float32Array(256), pMinZ = new Float32Array(256);
const pMaxX = new Float32Array(256), pMaxY = new Float32Array(256), pMaxZ = new Float32Array(256);
const sqMinX = new Float32Array(16), sqMinY = new Float32Array(16), sqMinZ = new Float32Array(16);
const sqMaxX = new Float32Array(16), sqMaxY = new Float32Array(16), sqMaxZ = new Float32Array(16);
const qMinX = new Float32Array(4), qMinY = new Float32Array(4), qMinZ = new Float32Array(4);
const qMaxX = new Float32Array(4), qMaxY = new Float32Array(4), qMaxZ = new Float32Array(4);
for (let q = 0; q < 4; q++) {
  let qnx = 10000, qny = 10000, qnz = 10000, qxx = -10000, qxy = -10000, qxz = -10000;
  const qxOff = (q & 1) * 8, qzOff = ((q >> 1) & 1) * 8;
  for (let s = 0; s < 4; s++) {
    const sqIdx = q * 4 + s;
    let snx = 10000, sny = 10000, snz = 10000, sxx = -10000, sxy = -10000, sxz = -10000;
    const sxOff = qxOff + (s & 1) * 4, szOff = qzOff + ((s >> 1) & 1) * 4;
    for (let k = 0; k < 16; k++) {
      const pi = sqIdx * 16 + k, gx = sxOff + (k & 3), gz = szOff + ((k >> 2) & 3);
      const cx = f((gx - 7.5) * 1.5), cz = f(gz * 1.5 + 5.0), hval = f(0.8 + ((gx * 7 + gz * 13) & 15) * 0.22);
      const bnx = f(cx - 0.55), bxx = f(cx + 0.55), bny = -1.5, bxy = f(-1.5 + hval), bnz = f(cz - 0.55), bxz = f(cz + 0.55);
      pMinX[pi] = bnx; pMinY[pi] = bny; pMinZ[pi] = bnz; pMaxX[pi] = bxx; pMaxY[pi] = bxy; pMaxZ[pi] = bxz;
      if (bnx < snx) snx = bnx; if (bny < sny) sny = bny; if (bnz < snz) snz = bnz;
      if (bxx > sxx) sxx = bxx; if (bxy > sxy) sxy = bxy; if (bxz > sxz) sxz = bxz;
    }
    sqMinX[sqIdx] = snx; sqMinY[sqIdx] = sny; sqMinZ[sqIdx] = snz; sqMaxX[sqIdx] = sxx; sqMaxY[sqIdx] = sxy; sqMaxZ[sqIdx] = sxz;
    if (snx < qnx) qnx = snx; if (sny < qny) qny = sny; if (snz < qnz) qnz = snz;
    if (sxx > qxx) qxx = sxx; if (sxy > qxy) qxy = sxy; if (sxz > qxz) qxz = sxz;
  }
  qMinX[q] = qnx; qMinY[q] = qny; qMinZ[q] = qnz; qMaxX[q] = qxx; qMaxY[q] = qxy; qMaxZ[q] = qxz;
}
const ox = 0, oy = f(3.2), oz = -2.5, lx = f(0.57735), ly = f(0.70710), lz = f(-0.40825);
const invLx = f(1 / lx), invLy = f(1 / ly), invLz = f(1 / lz), rz = 1.25, invZ = f(1 / 1.25);
let total = 0;
for (let py = 0; py < h; py++) {
  const v = f(1 - ((py + 0.5) / 720) * 2), ry = f(v * 0.65 - 0.14);
  const invY = (ry > -0.0001 && ry < 0.0001) ? 10000 : f(1 / ry);
  for (let px = 0; px < w; px++) {
    const u = f(((px + 0.5) / 1280) * 2 - 1), rx = f(u * 1.15);
    const invX = (rx > -0.0001 && rx < 0.0001) ? 10000 : f(1 / rx);
    let bestT = 120.0, bestId = -1;
    for (let q = 0; q < 4; q++) {
      const tx1 = (qMinX[q] - ox) * invX, tx2 = (qMaxX[q] - ox) * invX;
      const ty1 = (qMinY[q] - oy) * invY, ty2 = (qMaxY[q] - oy) * invY;
      const tz1 = (qMinZ[q] - oz) * invZ, tz2 = (qMaxZ[q] - oz) * invZ;
      const tmin = Math.max(Math.min(tx1, tx2), Math.min(ty1, ty2), Math.min(tz1, tz2));
      const tfar = Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2), Math.max(tz1, tz2));
      if (tfar >= tmin && tfar > 0 && tmin < bestT) {
        for (let s = 0; s < 4; s++) {
          const sq = q * 4 + s;
          const stx1 = (sqMinX[sq] - ox) * invX, stx2 = (sqMaxX[sq] - ox) * invX;
          const sty1 = (sqMinY[sq] - oy) * invY, sty2 = (sqMaxY[sq] - oy) * invY;
          const stz1 = (sqMinZ[sq] - oz) * invZ, stz2 = (sqMaxZ[sq] - oz) * invZ;
          const stmin = Math.max(Math.min(stx1, stx2), Math.min(sty1, sty2), Math.min(stz1, stz2));
          const stfar = Math.min(Math.max(stx1, stx2), Math.max(sty1, sty2), Math.max(stz1, stz2));
          if (stfar >= stmin && stfar > 0 && stmin < bestT) {
            for (let k = 0; k < 16; k++) {
              const pi = sq * 16 + k;
              const ptx1 = (pMinX[pi] - ox) * invX, ptx2 = (pMaxX[pi] - ox) * invX;
              const pty1 = (pMinY[pi] - oy) * invY, pty2 = (pMaxY[pi] - oy) * invY;
              const ptz1 = (pMinZ[pi] - oz) * invZ, ptz2 = (pMaxZ[pi] - oz) * invZ;
              const ptmin = Math.max(Math.min(ptx1, ptx2), Math.min(pty1, pty2), Math.min(ptz1, ptz2));
              const ptfar = Math.min(Math.max(ptx1, ptx2), Math.max(pty1, pty2), Math.max(ptz1, ptz2));
              if (ptfar >= ptmin && ptfar > 0 && ptmin < bestT) {
                const th = ptmin > 0 ? ptmin : ptfar;
                if (th < bestT) { bestT = th; bestId = pi; }
              }
            }
          }
        }
      }
    }
    if (bestId >= 0) {
      let shadow = 0;
      const hx = ox + rx * bestT + lx * 0.01, hy = oy + ry * bestT + ly * 0.01, hz = oz + rz * bestT + lz * 0.01;
      for (let q = 0; q < 4 && !shadow; q++) {
        const tx1 = (qMinX[q] - hx) * invLx, tx2 = (qMaxX[q] - hx) * invLx;
        const ty1 = (qMinY[q] - hy) * invLy, ty2 = (qMaxY[q] - hy) * invLy;
        const tz1 = (qMinZ[q] - hz) * invLz, tz2 = (qMaxZ[q] - hz) * invLz;
        const tmin = Math.max(Math.min(tx1, tx2), Math.min(ty1, ty2), Math.min(tz1, tz2));
        const tfar = Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2), Math.max(tz1, tz2));
        if (tfar >= tmin && tfar > 0 && tmin < 40.0) {
          for (let s = 0; s < 4 && !shadow; s++) {
            const sq = q * 4 + s;
            for (let k = 0; k < 16 && !shadow; k++) {
              const pi = sq * 16 + k;
              const ptx1 = (pMinX[pi] - hx) * invLx, ptx2 = (pMaxX[pi] - hx) * invLx;
              const pty1 = (pMinY[pi] - hy) * invLy, pty2 = (pMaxY[pi] - hy) * invLy;
              const ptz1 = (pMinZ[pi] - hz) * invLz, ptz2 = (pMaxZ[pi] - hz) * invLz;
              const ptmin = Math.max(Math.min(ptx1, ptx2), Math.min(pty1, pty2), Math.min(ptz1, ptz2));
              const ptfar = Math.min(Math.max(ptx1, ptx2), Math.max(pty1, pty2), Math.max(ptz1, ptz2));
              if (ptfar >= ptmin && ptfar > 0 && ptmin < 40.0) shadow = 1;
            }
          }
        }
      }
      total += (bestId + 1) * 2 + shadow;
    }
  }
}
console.log(total);
