'use strict';

function clamp01(x) {
  const a = x < 0.0 ? 0.0 : x;
  return a > 1.0 ? 1.0 : a;
}

function sminPoly(a, b, k) {
  const diff = a >= b ? (a - b) : (b - a);
  const h = (k - diff > 0.0 ? k - diff : 0.0) / k;
  return (a < b ? a : b) - h * h * k * 0.25;
}

function mapObj(px, py, pz) {
  const dy0 = py - 0.15;
  const dCore = Math.sqrt(px * px + dy0 * dy0 + pz * pz) - 0.78;
  const ty = dy0 * 0.8660254 - pz * 0.5;
  const tz = dy0 * 0.5 + pz * 0.8660254;
  const qx = Math.sqrt(px * px + tz * tz) - 1.15;
  const dTorus = Math.sqrt(qx * qx + ty * ty) - 0.24;
  return sminPoly(dCore, dTorus, 0.36);
}

function mapScene(px, py, pz) {
  const dPlane = py + 1.0;
  const dObj = mapObj(px, py, pz);
  return dPlane < dObj ? dPlane : dObj;
}

function acesTonemap(x) {
  const num = x * (2.51 * x + 0.03);
  const den = x * (2.43 * x + 0.59) + 0.14;
  return clamp01(num / den);
}

const w = 512;
const h = 512;
const maxSteps = 20;
const shadowSteps = 5;

const roX = 0.0;
const roY = 1.05;
const roZ = -3.45;

const fLen = Math.sqrt(1.00 * 1.00 + 3.45 * 3.45);
const fwY = -1.00 / fLen;
const fwZ = 3.45 / fLen;
const upY = fwZ;
const upZ = -fwY;

const lLen = Math.sqrt(0.60 * 0.60 + 0.85 * 0.85 + 0.55 * 0.55);
const lx = 0.60 / lLen;
const ly = 0.85 / lLen;
const lz = -0.55 / lLen;

const rowChk = new Float64Array(h);

for (let py = 0; py < h; py++) {
  const v = 1.0 - ((py + 0.5) / 512.0) * 2.0;
  let lineSum = 0;

  for (let px = 0; px < w; px++) {
    const u = ((px + 0.5) / 512.0) * 2.0 - 1.0;

    const rxRaw = u;
    const ryRaw = v * upY + 1.65 * fwY;
    const rzRaw = v * upZ + 1.65 * fwZ;
    const rInv = 1.0 / Math.sqrt(rxRaw * rxRaw + ryRaw * ryRaw + rzRaw * rzRaw);
    const rdx = rxRaw * rInv;
    const rdy = ryRaw * rInv;
    const rdz = rzRaw * rInv;

    let t = 0.8;
    let hit = 0;
    let step = 0;
    while (step < maxSteps) {
      const d = mapScene(roX + rdx * t, roY + rdy * t, roZ + rdz * t);
      if (d < 0.003) {
        hit = 1;
        step = maxSteps;
      } else {
        t += d;
        if (t > 11.0) {
          step = maxSteps;
        } else {
          step++;
        }
      }
    }

    const skyT = clamp01(rdy * 0.5 + 0.5);
    const skyR = 0.58 * (1.0 - skyT) + 0.06 * skyT;
    const skyG = 0.68 * (1.0 - skyT) + 0.14 * skyT;
    const skyB = 0.86 * (1.0 - skyT) + 0.34 * skyT;

    let colR = skyR;
    let colG = skyG;
    let colB = skyB;

    if (hit === 1) {
      const hx = roX + rdx * t;
      const hy = roY + rdy * t;
      const hz = roZ + rdz * t;

      const eps = 0.0015;
      const d1 = mapScene(hx + eps, hy - eps, hz - eps);
      const d2 = mapScene(hx - eps, hy - eps, hz + eps);
      const d3 = mapScene(hx - eps, hy + eps, hz - eps);
      const d4 = mapScene(hx + eps, hy + eps, hz + eps);
      const nxR = d1 - d2 - d3 + d4;
      const nyR = -d1 - d2 + d3 + d4;
      const nzR = -d1 + d2 - d3 + d4;
      const nInv = 1.0 / Math.sqrt(nxR * nxR + nyR * nyR + nzR * nzR + 1e-12);
      const nx = nxR * nInv;
      const ny = nyR * nInv;
      const nz = nzR * nInv;

      let sh = 1.0;
      let st = 0.06;
      let sStep = 0;
      while (sStep < shadowSteps) {
        const shD = mapScene(hx + lx * st, hy + ly * st, hz + lz * st);
        if (shD < 0.002) {
          sh = 0.0;
          sStep = shadowSteps;
        } else {
          const pen = 10.0 * shD / st;
          if (pen < sh) sh = pen;
          st += shD > 0.08 ? shD : 0.08;
          if (st > 4.5) {
            sStep = shadowSteps;
          } else {
            sStep++;
          }
        }
      }
      sh = clamp01(sh);

      const ao1 = 0.10;
      const ao2 = 0.28;
      const occ1 = ao1 - mapScene(hx + nx * ao1, hy + ny * ao1, hz + nz * ao1);
      const occ2 = ao2 - mapScene(hx + nx * ao2, hy + ny * ao2, hz + nz * ao2);
      const ao = clamp01(1.0 - 2.4 * (occ1 + 0.65 * occ2));

      const dPl = hy + 1.0;
      const dOb = mapObj(hx, hy, hz);
      let albR, albG, albB, specPow;
      if (dPl < dOb + 0.002) {
        const cx = hx >= 0.0 ? Math.trunc(hx * 1.25) : (Math.trunc(hx * 1.25) - 1);
        const cz = hz >= 0.0 ? Math.trunc(hz * 1.25) : (Math.trunc(hz * 1.25) - 1);
        if (((cx + cz) & 1) === 0) {
          albR = 0.34; albG = 0.37; albB = 0.43;
        } else {
          albR = 0.17; albG = 0.19; albB = 0.24;
        }
        specPow = 0.12;
      } else {
        const blendK = clamp01(hy * 0.55 + 0.45);
        albR = 0.08 * (1.0 - blendK) + 0.96 * blendK;
        albG = 0.54 * (1.0 - blendK) + 0.38 * blendK;
        albB = 0.72 * (1.0 - blendK) + 0.14 * blendK;
        specPow = 0.65;
      }

      const ndotl = clamp01(nx * lx + ny * ly + nz * lz);
      const hfx = lx - rdx;
      const hfy = ly - rdy;
      const hfz = lz - rdz;
      const hfInv = 1.0 / Math.sqrt(hfx * hfx + hfy * hfy + hfz * hfz + 1e-12);
      const ndoth = clamp01(nx * hfx * hfInv + ny * hfy * hfInv + nz * hfz * hfInv);
      const s2 = ndoth * ndoth;
      const s4 = s2 * s2;
      const s8 = s4 * s4;
      const s16 = s8 * s8;
      const spec = s16 * s16 * specPow * sh;

      const skyFill = clamp01(0.5 + 0.5 * ny) * ao;
      const bounce = clamp01(-ny) * ao * 0.25;
      const ndotv = clamp01(-(nx * rdx + ny * rdy + nz * rdz));
      const f1 = 1.0 - ndotv;
      const fresnel = f1 * f1 * f1 * ao * 0.35;

      const litR = albR * (1.65 * ndotl * sh + 0.32 * skyFill + 0.28 * bounce) + spec * 1.15 + fresnel * 0.35;
      const litG = albG * (1.55 * ndotl * sh + 0.42 * skyFill + 0.22 * bounce) + spec * 1.08 + fresnel * 0.55;
      const litB = albB * (1.38 * ndotl * sh + 0.64 * skyFill + 0.18 * bounce) + spec * 0.95 + fresnel * 0.78;

      const fog = clamp01((t - 2.2) / 7.5);
      const fog2 = fog * fog;
      colR = litR * (1.0 - fog2) + skyR * fog2;
      colG = litG * (1.0 - fog2) + skyG * fog2;
      colB = litB * (1.0 - fog2) + skyB * fog2;
    }

    const tr = Math.sqrt(acesTonemap(colR));
    const tg = Math.sqrt(acesTonemap(colG));
    const tb = Math.sqrt(acesTonemap(colB));

    const r8 = Math.trunc(tr * 255.0);
    const g8 = Math.trunc(tg * 255.0);
    const b8 = Math.trunc(tb * 255.0);
    lineSum += r8 * 3 + g8 * 5 + b8 * 7;
  }
  rowChk[py] = lineSum;
}

let totalChk = 0;
for (let py = 0; py < h; py++) {
  totalChk += rowChk[py];
}
console.log(totalChk);
