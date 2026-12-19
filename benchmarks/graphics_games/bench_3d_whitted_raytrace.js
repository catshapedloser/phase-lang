"use strict";

function clampF64(x, lo, hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

function absF64(x) {
  return x < 0.0 ? -x : x;
}

function lerpF64(a, b, t) {
  return a + (b - a) * t;
}

function acesGamma(x) {
  const cx = x > 0.0 ? x : 0.0;
  const num = cx * (2.51 * cx + 0.03);
  const den = cx * (2.43 * cx + 0.59) + 0.14;
  const mapped = clampF64(num / den, 0.0, 1.0);
  return Math.sqrt(mapped);
}

function hitSphere(ox, oy, oz, dx, dy, dz, cx, cy, cz, r, tMax) {
  const ocx = ox - cx;
  const ocy = oy - cy;
  const ocz = oz - cz;
  const b = ocx * dx + ocy * dy + ocz * dz;
  const c = ocx * ocx + ocy * ocy + ocz * ocz - r * r;
  const disc = b * b - c;
  if (disc <= 0.0) return -1.0;
  const sq = Math.sqrt(disc);
  const t0 = -b - sq;
  if (t0 > 0.001 && t0 < tMax) return t0;
  const t1 = -b + sq;
  if (t1 > 0.001 && t1 < tMax) return t1;
  return -1.0;
}

function inShadow(ox, oy, oz, lx, ly, lz, maxDist) {
  if (hitSphere(ox, oy, oz, lx, ly, lz, 0.05, 0.38, -0.55, 1.38, maxDist) > 0.0) return 0.18;
  if (hitSphere(ox, oy, oz, lx, ly, lz, -2.05, 0.05, 0.95, 1.05, maxDist) > 0.0) return 0.58;
  if (hitSphere(ox, oy, oz, lx, ly, lz, 2.10, -0.02, 0.55, 0.98, maxDist) > 0.0) return 0.18;
  return 1.0;
}

function checkerDark(px, pz) {
  const s = Math.floor(px * 0.90) + Math.floor(pz * 0.90);
  const halfS = Math.floor(s * 0.5);
  const rem = s - 2.0 * halfS;
  return rem < 0.5 ? 1 : 0;
}

function evalSkyR(dx, dy, dz) {
  const t = clampF64(dy * 0.85 + 0.15, 0.0, 1.0);
  const hz = 1.0 - clampF64(absF64(dy) * 4.0, 0.0, 1.0);
  const hz2 = hz * hz;
  const ld = clampF64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
  const l2 = ld * ld;
  const l4 = l2 * l2;
  const l8 = l4 * l4;
  const l16 = l8 * l8;
  return lerpF64(0.10, 0.02, t) + 0.18 * hz2 + 0.42 * l16;
}

function evalSkyG(dx, dy, dz) {
  const t = clampF64(dy * 0.85 + 0.15, 0.0, 1.0);
  const hz = 1.0 - clampF64(absF64(dy) * 4.0, 0.0, 1.0);
  const hz2 = hz * hz;
  const ld = clampF64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
  const l2 = ld * ld;
  const l4 = l2 * l2;
  const l8 = l4 * l4;
  const l16 = l8 * l8;
  return lerpF64(0.13, 0.05, t) + 0.21 * hz2 + 0.36 * l16;
}

function evalSkyB(dx, dy, dz) {
  const t = clampF64(dy * 0.85 + 0.15, 0.0, 1.0);
  const hz = 1.0 - clampF64(absF64(dy) * 4.0, 0.0, 1.0);
  const hz2 = hz * hz;
  const ld = clampF64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
  const l2 = ld * ld;
  const l4 = l2 * l2;
  const l8 = l4 * l4;
  const l16 = l8 * l8;
  return lerpF64(0.22, 0.14, t) + 0.28 * hz2 + 0.30 * l16;
}

function renderWhittedRaytrace(fbR, fbG, fbB) {
  const floorY = -1.0;

  const camX = 0.0;
  const camY = 1.05;
  const camZ = 5.20;

  const fxRaw = 0.0 - camX;
  const fyRaw = 0.30 - camY;
  const fzRaw = -0.35 - camZ;
  const invF = 1.0 / Math.sqrt(fxRaw * fxRaw + fyRaw * fyRaw + fzRaw * fzRaw);
  const fwdX = fxRaw * invF;
  const fwdY = fyRaw * invF;
  const fwdZ = fzRaw * invF;

  const invRX = 1.0 / Math.sqrt(fwdZ * fwdZ + fwdX * fwdX);
  const rgtX = -fwdZ * invRX;
  const rgtY = 0.0;
  const rgtZ = fwdX * invRX;

  const upX = rgtY * fwdZ - rgtZ * fwdY;
  const upY = rgtZ * fwdX - rgtX * fwdZ;
  const upZ = rgtX * fwdY - rgtY * fwdX;

  const l1x = 4.8, l1y = 6.4, l1z = 4.2;
  const l2x = -5.2, l2y = 4.2, l2z = -1.8;

  const invW = 1.0 / 512.0;
  const invH = 1.0 / 288.0;
  const aspect = 512.0 * invH;
  const pi = 3.14159265358979323846;
  const f0Glass = 0.042580332409972295;

  for (let idx = 0; idx < 147456; idx++) {
    const pyI = (idx / 512) | 0;
    const pxI = idx - pyI * 512;

    const u = ((pxI + 0.5) * invW * 2.0 - 1.0) * aspect * 0.46;
    const v = (1.0 - (pyI + 0.5) * invH * 2.0) * 0.46;

    const rdxR = fwdX + rgtX * u + upX * v;
    const rdyR = fwdY + rgtY * u + upY * v;
    const rdzR = fwdZ + rgtZ * u + upZ * v;
    const invRD = 1.0 / Math.sqrt(rdxR * rdxR + rdyR * rdyR + rdzR * rdzR);

    let ox = camX, oy = camY, oz = camZ;
    let dx = rdxR * invRD, dy = rdyR * invRD, dz = rdzR * invRD;

    let accR = 0.0, accG = 0.0, accB = 0.0;
    let trR = 1.0, trG = 1.0, trB = 1.0;

    for (let bounce = 0; bounce < 5; bounce++) {
      let tBest = 100.0;
      let hitMat = -1;

      const ts0 = hitSphere(ox, oy, oz, dx, dy, dz, 0.05, 0.38, -0.55, 1.38, tBest);
      if (ts0 > 0.0) { tBest = ts0; hitMat = 1; }
      const ts1 = hitSphere(ox, oy, oz, dx, dy, dz, -2.05, 0.05, 0.95, 1.05, tBest);
      if (ts1 > 0.0) { tBest = ts1; hitMat = 2; }
      const ts2 = hitSphere(ox, oy, oz, dx, dy, dz, 2.10, -0.02, 0.55, 0.98, tBest);
      if (ts2 > 0.0) { tBest = ts2; hitMat = 3; }
      const ts3 = hitSphere(ox, oy, oz, dx, dy, dz, -0.85, 2.25, -2.65, 0.58, tBest);
      if (ts3 > 0.0) { tBest = ts3; hitMat = 4; }

      if (absF64(dy) > 0.0001) {
        const tf = (floorY - oy) / dy;
        if (tf > 0.001 && tf < tBest) {
          tBest = tf;
          hitMat = 0;
        }
      }

      if (hitMat < 0) {
        accR += trR * evalSkyR(dx, dy, dz);
        accG += trG * evalSkyG(dx, dy, dz);
        accB += trB * evalSkyB(dx, dy, dz);
        break;
      }

      const hx = ox + dx * tBest;
      const hy = oy + dy * tBest;
      const hz = oz + dz * tBest;

      let nx = 0.0, ny = 1.0, nz = 0.0;
      if (hitMat === 1) {
        const invN = 1.0 / 1.38;
        nx = (hx - 0.05) * invN; ny = (hy - 0.38) * invN; nz = (hz + 0.55) * invN;
      } else if (hitMat === 2) {
        const invN = 1.0 / 1.05;
        nx = (hx + 2.05) * invN; ny = (hy - 0.05) * invN; nz = (hz - 0.95) * invN;
      } else if (hitMat === 3) {
        const invN = 1.0 / 0.98;
        nx = (hx - 2.10) * invN; ny = (hy + 0.02) * invN; nz = (hz - 0.55) * invN;
      } else if (hitMat === 4) {
        const invN = 1.0 / 0.58;
        nx = (hx + 0.85) * invN; ny = (hy - 2.25) * invN; nz = (hz + 2.65) * invN;
      }

      const vx = -dx, vy = -dy, vz = -dz;

      if (hitMat === 4) {
        const ndvE = clampF64(nx * vx + ny * vy + nz * vz, 0.0, 1.0);
        const rim = 1.0 - ndvE;
        accR += trR * lerpF64(1.40, 3.80, rim);
        accG += trG * lerpF64(3.40, 2.10, rim);
        accB += trB * lerpF64(4.20, 0.55, rim);
        break;
      }

      if (hitMat === 2) {
        const rdnG = dx * nx + dy * ny + dz * nz;
        const entering = rdnG < 0.0;
        const nex = entering ? nx : -nx;
        const ney = entering ? ny : -ny;
        const nez = entering ? nz : -nz;
        const eta = entering ? (1.0 / 1.52) : 1.52;

        const cosI = clampF64(-(dx * nex + dy * ney + dz * nez), 0.0, 1.0);
        const omc = 1.0 - cosI;
        const omc2 = omc * omc;
        const fres = f0Glass + (1.0 - f0Glass) * (omc2 * omc2 * omc);

        const rdnEff = dx * nex + dy * ney + dz * nez;
        const rfx = dx - 2.0 * rdnEff * nex;
        const rfy = dy - 2.0 * rdnEff * ney;
        const rfz = dz - 2.0 * rdnEff * nez;

        const sr = evalSkyR(rfx, rfy, rfz);
        const sg = evalSkyG(rfx, rfy, rfz);
        const sb = evalSkyB(rfx, rfy, rfz);

        const l1dxG = l1x - hx, l1dyG = l1y - hy, l1dzG = l1z - hz;
        const invL1G = 1.0 / Math.sqrt(l1dxG * l1dxG + l1dyG * l1dyG + l1dzG * l1dzG);
        const rdl1 = clampF64((rfx * l1dxG + rfy * l1dyG + rfz * l1dzG) * invL1G, 0.0, 1.0);
        const sg2 = rdl1 * rdl1;
        const sg4 = sg2 * sg2;
        const sg8 = sg4 * sg4;
        const sg16 = sg8 * sg8;
        const sg32 = sg16 * sg16;
        const specG = sg32 * 2.8;

        accR += trR * (fres * sr + specG * 1.1);
        accG += trG * (fres * sg + specG * 1.05);
        accB += trB * (fres * sb + specG * 1.0);

        const kTir = 1.0 - eta * eta * (1.0 - cosI * cosI);
        if (kTir < 0.0) {
          ox = hx + nex * 0.002; oy = hy + ney * 0.002; oz = hz + nez * 0.002;
          dx = rfx; dy = rfy; dz = rfz;
        } else {
          const sqK = Math.sqrt(kTir);
          const coeff = eta * cosI - sqK;
          const txR = eta * dx + coeff * nex;
          const tyR = eta * dy + coeff * ney;
          const tzR = eta * dz + coeff * nez;
          const invT = 1.0 / Math.sqrt(txR * txR + tyR * tyR + tzR * tzR);
          ox = hx - nex * 0.002; oy = hy - ney * 0.002; oz = hz - nez * 0.002;
          dx = txR * invT; dy = tyR * invT; dz = tzR * invT;
        }
        const att = 1.0 - fres * 0.45;
        trR *= att * 0.93;
        trG *= att * 0.97;
        trB *= att * 1.00;
      } else {
        let ar = 0.72, ag = 0.70, ab = 0.66;
        let rough = 0.30, metallic = 0.0, reflK = 0.24;

        if (hitMat === 0) {
          if (checkerDark(hx, hz) === 1) {
            ar = 0.06; ag = 0.08; ab = 0.12; rough = 0.22; reflK = 0.32;
          } else {
            ar = 0.62; ag = 0.61; ab = 0.58; rough = 0.36; reflK = 0.18;
          }
        } else if (hitMat === 1) {
          ar = 0.95; ag = 0.76; ab = 0.36; rough = 0.08; metallic = 0.95; reflK = 0.84;
        } else {
          ar = 0.92; ag = 0.24; ab = 0.26; rough = 0.44; metallic = 0.05; reflK = 0.14;
        }

        const ndvR = nx * vx + ny * vy + nz * vz;
        const ndv = ndvR > 0.001 ? ndvR : 0.001;

        const l1dxR = l1x - hx, l1dyR = l1y - hy, l1dzR = l1z - hz;
        const d1Sq = l1dxR * l1dxR + l1dyR * l1dyR + l1dzR * l1dzR;
        const d1 = Math.sqrt(d1Sq);
        const invD1 = 1.0 / d1;
        const l1dx = l1dxR * invD1, l1dy = l1dyR * invD1, l1dz = l1dzR * invD1;

        const sh1 = inShadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l1dx, l1dy, l1dz, d1);
        const ndl1R = nx * l1dx + ny * l1dy + nz * l1dz;
        const ndl1 = ndl1R > 0.0 ? ndl1R : 0.0;

        const h1xR = vx + l1dx, h1yR = vy + l1dy, h1zR = vz + l1dz;
        const invH1 = 1.0 / Math.sqrt(h1xR * h1xR + h1yR * h1yR + h1zR * h1zR + 0.000000000001);
        const ndh1R = (nx * h1xR + ny * h1yR + nz * h1zR) * invH1;
        const ndh1 = ndh1R > 0.0 ? ndh1R : 0.0;

        const aR = rough * rough;
        const a2 = aR * aR;
        const den1 = ndh1 * ndh1 * (a2 - 1.0) + 1.0;
        const ndf1 = a2 / (pi * den1 * den1 + 0.000000000001);
        const kg = (rough + 1.0) * (rough + 1.0) * 0.125;
        const g1 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl1 / (ndl1 * (1.0 - kg) + kg));
        const spec1 = (ndf1 * g1) / (4.0 * ndv * ndl1 + 0.001);
        const att1 = 38.0 / (1.0 + d1Sq * 0.18);

        const l2dxR = l2x - hx, l2dyR = l2y - hy, l2dzR = l2z - hz;
        const d2Sq = l2dxR * l2dxR + l2dyR * l2dyR + l2dzR * l2dzR;
        const d2 = Math.sqrt(d2Sq);
        const invD2 = 1.0 / d2;
        const l2dx = l2dxR * invD2, l2dy = l2dyR * invD2, l2dz = l2dzR * invD2;

        const sh2 = inShadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l2dx, l2dy, l2dz, d2);
        const ndl2R = nx * l2dx + ny * l2dy + nz * l2dz;
        const ndl2 = ndl2R > 0.0 ? ndl2R : 0.0;

        const h2xR = vx + l2dx, h2yR = vy + l2dy, h2zR = vz + l2dz;
        const invH2 = 1.0 / Math.sqrt(h2xR * h2xR + h2yR * h2yR + h2zR * h2zR + 0.000000000001);
        const ndh2R = (nx * h2xR + ny * h2yR + nz * h2zR) * invH2;
        const ndh2 = ndh2R > 0.0 ? ndh2R : 0.0;

        const den2 = ndh2 * ndh2 * (a2 - 1.0) + 1.0;
        const ndf2 = a2 / (pi * den2 * den2 + 0.000000000001);
        const g2 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl2 / (ndl2 * (1.0 - kg) + kg));
        const spec2 = (ndf2 * g2) / (4.0 * ndv * ndl2 + 0.001);
        const att2 = 22.0 / (1.0 + d2Sq * 0.22);

        const f0r = lerpF64(0.04, ar, metallic);
        const f0g = lerpF64(0.04, ag, metallic);
        const f0b = lerpF64(0.04, ab, metallic);
        const omv = 1.0 - ndv;
        const omv2 = omv * omv;
        const fk = omv2 * omv2 * omv;
        const fr = f0r + (1.0 - f0r) * fk;
        const fg = f0g + (1.0 - f0g) * fk;
        const fb = f0b + (1.0 - f0b) * fk;

        const kdr = (1.0 - fr) * (1.0 - metallic) / pi;
        const kdg = (1.0 - fg) * (1.0 - metallic) / pi;
        const kdb = (1.0 - fb) * (1.0 - metallic) / pi;

        let lr = (kdr * ar + fr * spec1) * 1.15 * att1 * ndl1 * sh1;
        let lg = (kdg * ag + fg * spec1) * 0.96 * att1 * ndl1 * sh1;
        let lb = (kdb * ab + fb * spec1) * 0.74 * att1 * ndl1 * sh1;

        lr += (kdr * ar + fr * spec2) * 0.42 * att2 * ndl2 * sh2;
        lg += (kdg * ag + fg * spec2) * 0.72 * att2 * ndl2 * sh2;
        lb += (kdb * ab + fb * spec2) * 1.12 * att2 * ndl2 * sh2;

        const exD = -0.85 - hx, eyD = 2.25 - hy, ezD = -2.65 - hz;
        const deSq = exD * exD + eyD * eyD + ezD * ezD;
        const invDE = 1.0 / Math.sqrt(deSq + 0.001);
        const ndleR = (nx * exD + ny * eyD + nz * ezD) * invDE;
        const ndle = ndleR > 0.0 ? ndleR : 0.0;
        const attE = ndle / (0.35 + deSq * 0.55);
        lr += ar * attE * 0.55;
        lg += ag * attE * 1.10;
        lb += ab * attE * 1.45;

        const hemi = ny * 0.5 + 0.5;
        lr += ar * lerpF64(0.06, 0.14, hemi);
        lg += ag * lerpF64(0.07, 0.16, hemi);
        lb += ab * lerpF64(0.10, 0.22, hemi);

        if (hitMat === 0) {
          const fog = 1.0 / (1.0 + tBest * tBest * 0.0045);
          lr = lerpF64(evalSkyR(dx, dy, dz), lr, fog);
          lg = lerpF64(evalSkyG(dx, dy, dz), lg, fog);
          lb = lerpF64(evalSkyB(dx, dy, dz), lb, fog);
        }

        accR += trR * lr;
        accG += trG * lg;
        accB += trB * lb;

        trR *= reflK * lerpF64(1.0, ar, metallic);
        trG *= reflK * lerpF64(1.0, ag, metallic);
        trB *= reflK * lerpF64(1.0, ab, metallic);

        if (trR < 0.01 && trG < 0.01 && trB < 0.01) {
          break;
        }

        const rdn = dx * nx + dy * ny + dz * nz;
        ox = hx + nx * 0.002; oy = hy + ny * 0.002; oz = hz + nz * 0.002;
        dx = dx - 2.0 * rdn * nx;
        dy = dy - 2.0 * rdn * ny;
        dz = dz - 2.0 * rdn * nz;
      }
    }

    fbR[idx] = clampF64(acesGamma(accR) * 255.0 + 0.5, 0.0, 255.0) | 0;
    fbG[idx] = clampF64(acesGamma(accG) * 255.0 + 0.5, 0.0, 255.0) | 0;
    fbB[idx] = clampF64(acesGamma(accB) * 255.0 + 0.5, 0.0, 255.0) | 0;
  }
}

const fbR = new Uint8Array(147456);
const fbG = new Uint8Array(147456);
const fbB = new Uint8Array(147456);
renderWhittedRaytrace(fbR, fbG, fbB);

let checksum = 0;
for (let idx = 0; idx < 147456; idx++) {
  const pyI = (idx / 512) | 0;
  const pxI = idx - pyI * 512;
  const w = ((pyI * 31 + pxI * 17) & 255) + 1;
  checksum += (fbR[idx] * 3 + fbG[idx] * 5 + fbB[idx] * 7) * w;
}
console.log("checksum=" + checksum);
