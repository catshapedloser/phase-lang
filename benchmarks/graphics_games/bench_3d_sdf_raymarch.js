"use strict";

const W = 640;
const H = 360;
const N_PIX = W * H;

function clampF64(x, lo, hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

function smin(a, b, k) {
  const diff = a - b;
  const absD = diff < 0.0 ? -diff : diff;
  const hRaw = k - absD;
  const h = hRaw > 0.0 ? hRaw / k : 0.0;
  const m = a < b ? a : b;
  return m - h * h * k * 0.25;
}

function sdfMetal(px, py, pz) {
  const qx = px;
  const qy = py - 1.32;
  const qz = pz;
  const ty = 0.8 * qy - 0.6 * qz;
  const tz = 0.6 * qy + 0.8 * qz;
  const tx = 0.96 * qx - 0.28 * ty;
  const ty2 = 0.28 * qx + 0.96 * ty;
  const qXZ = Math.sqrt(tx * tx + tz * tz) - 0.86;
  const dTorus = Math.sqrt(qXZ * qXZ + ty2 * ty2) - 0.25;
  const dCore = Math.sqrt(qx * qx + qy * qy + qz * qz) - 0.50;
  return smin(dTorus, dCore, 0.45);
}

function sdfC1(px, py, pz) {
  const dx = px + 1.38;
  const dy = py - 0.72;
  const dz = pz - 0.65;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.34;
}

function sdfC2(px, py, pz) {
  const dx = px - 1.42;
  const dy = py - 0.68;
  const dz = pz - 0.55;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - 0.32;
}

function sdfScene(px, py, pz) {
  let d = py;
  const by = py - 1.32;
  const bs = px * px + by * by + pz * pz;
  if (bs > 5.76) {
    const db = Math.sqrt(bs) - 2.05;
    return db < d ? db : d;
  }
  const dm = sdfMetal(px, py, pz);
  if (dm < d) d = dm;
  const d1 = sdfC1(px, py, pz);
  if (d1 < d) d = d1;
  const d2 = sdfC2(px, py, pz);
  if (d2 < d) d = d2;
  return d;
}

function sceneMat(px, py, pz) {
  let d = py;
  let mat = 0;
  const dm = sdfMetal(px, py, pz);
  if (dm < d) { d = dm; mat = 1; }
  const d1 = sdfC1(px, py, pz);
  if (d1 < d) { d = d1; mat = 2; }
  const d2 = sdfC2(px, py, pz);
  if (d2 < d) { mat = 3; }
  return mat;
}

function acesGamma(x) {
  const cx = x > 0.0 ? x : 0.0;
  const num = cx * (2.51 * cx + 0.03);
  const den = cx * (2.43 * cx + 0.59) + 0.14;
  return Math.sqrt(clampF64(num / den, 0.0, 1.0));
}

function checkerDark(px, pz) {
  const s = Math.floor(px * 1.25) + Math.floor(pz * 1.25);
  const halfS = Math.floor(s * 0.5);
  const rem = s - 2.0 * halfS;
  return rem < 0.5 ? 1 : 0;
}

function softShadow(ox, oy, oz, lx, ly, lz) {
  let sh = 1.0;
  let st = 0.08;
  for (let i = 0; i < 6; i++) {
    const sd = sdfScene(ox + lx * st, oy + ly * st, oz + lz * st);
    if (sd < 0.003) return 0.0;
    const cand = 8.0 * sd / st;
    if (cand < sh) sh = cand;
    st += clampF64(sd, 0.10, 0.85);
    if (st > 6.5) break;
  }
  return clampF64(sh, 0.0, 1.0);
}

function calcAO(px, py, pz, nx, ny, nz) {
  const dd1 = sdfScene(px + nx * 0.06, py + ny * 0.06, pz + nz * 0.06);
  const dd2 = sdfScene(px + nx * 0.22, py + ny * 0.22, pz + nz * 0.22);
  const ao = (0.06 - dd1) + (0.22 - dd2) * 0.65;
  return clampF64(1.0 - 2.4 * ao, 0.08, 1.0);
}

function renderSDF(fbR, fbG, fbB) {
  const rox = 0.0;
  const roy = 1.85;
  const roz = 4.6;

  const fy = 1.12 - roy;
  const fz = 0.0 - roz;
  const invF = 1.0 / Math.sqrt(fy * fy + fz * fz);
  const wwy = fy * invF;
  const wwz = fz * invF;
  const vy = -wwz;
  const vz = wwy;
  const fl = 1.85;

  const invL = 1.0 / Math.sqrt(0.58 * 0.58 + 0.72 * 0.72 + 0.38 * 0.38);
  const lx = 0.58 * invL;
  const ly = 0.72 * invL;
  const lz = 0.38 * invL;

  for (let y = 0; y < H; y++) {
    const v = (360.0 - 2.0 * (y + 0.5)) / 360.0;
    for (let x = 0; x < W; x++) {
      const u = (2.0 * (x + 0.5) - 640.0) / 360.0;
      const rx = u;
      const ry = v * vy + fl * wwy;
      const rz = v * vz + fl * wwz;
      const invR = 1.0 / Math.sqrt(rx * rx + ry * ry + rz * rz);
      const rdx = rx * invR;
      const rdy = ry * invR;
      const rdz = rz * invR;

      let t = 0.0;
      let hit = 0;

      for (let step = 0; step < 20; step++) {
        const px = rox + rdx * t;
        const py = roy + rdy * t;
        const pz = roz + rdz * t;
        const d = sdfScene(px, py, pz);
        if (d < 0.004) {
          hit = 1;
          break;
        }
        t += d;
        if (t > 14.0) break;
      }

      if (hit === 0 && rdy < -0.002) {
        const tFl = -roy / rdy;
        if (tFl > 0.0 && tFl < 38.0) {
          t = tFl;
          hit = 1;
        }
      }

      const tSky = clampF64(rdy * 0.85 + 0.15, 0.0, 1.0);
      const ay = rdy < 0.0 ? -rdy : rdy;
      const hz = 1.0 - clampF64(ay * 4.5, 0.0, 1.0);
      const hz2 = hz * hz;
      const sdRaw = rdx * lx + rdy * ly + rdz * lz;
      const sd = sdRaw > 0.0 ? sdRaw : 0.0;
      const s2 = sd * sd;
      const s4 = s2 * s2;
      const s8 = s4 * s4;
      const s16 = s8 * s8;
      const s32 = s16 * s16;
      const s64 = s32 * s32;
      const sunK = s8 * 0.18 + s64 * 1.8;

      const skr = 0.11 * (1.0 - tSky) + 0.015 * tSky + 0.34 * hz2 + 1.35 * sunK;
      const skg = 0.08 * (1.0 - tSky) + 0.030 * tSky + 0.15 * hz2 + 0.88 * sunK;
      const skb = 0.20 * (1.0 - tSky) + 0.110 * tSky + 0.22 * hz2 + 0.52 * sunK;

      let cr = skr;
      let cg = skg;
      let cb = skb;

      const tMax = hit === 1 ? t : 14.0;
      const tc1 = clampF64((-1.38 - rox) * rdx + (0.72 - roy) * rdy + (0.65 - roz) * rdz, 0.0, tMax);
      const vc1x = rox + rdx * tc1 + 1.38;
      const vc1y = roy + rdy * tc1 - 0.72;
      const vc1z = roz + rdz * tc1 - 0.65;
      const g1 = 0.085 / (0.07 + (vc1x * vc1x + vc1y * vc1y + vc1z * vc1z) * 5.2);

      const tc2 = clampF64((1.42 - rox) * rdx + (0.68 - roy) * rdy + (0.55 - roz) * rdz, 0.0, tMax);
      const vc2x = rox + rdx * tc2 - 1.42;
      const vc2y = roy + rdy * tc2 - 0.68;
      const vc2z = roz + rdz * tc2 - 0.55;
      const g2 = 0.085 / (0.07 + (vc2x * vc2x + vc2y * vc2y + vc2z * vc2z) * 5.2);

      const glowR = g2 * 1.65 + g1 * 0.08;
      const glowG = g1 * 1.18 + g2 * 0.22;
      const glowB = g1 * 1.68 + g2 * 0.62;

      if (hit === 1) {
        const px = rox + rdx * t;
        const py = roy + rdy * t;
        const pz = roz + rdz * t;

        const mat = py < 0.006 ? 0 : sceneMat(px, py, pz);
        let nx = 0.0, ny = 1.0, nz = 0.0;
        if (mat !== 0) {
          const eps = 0.0012;
          const e1 = sdfScene(px + eps, py - eps, pz - eps);
          const e2 = sdfScene(px - eps, py - eps, pz + eps);
          const e3 = sdfScene(px - eps, py + eps, pz - eps);
          const e4 = sdfScene(px + eps, py + eps, pz + eps);
          const nxRaw = e1 - e2 - e3 + e4;
          const nyRaw = -e1 - e2 + e3 + e4;
          const nzRaw = -e1 + e2 - e3 + e4;
          const invN = 1.0 / Math.sqrt(nxRaw * nxRaw + nyRaw * nyRaw + nzRaw * nzRaw);
          nx = nxRaw * invN;
          ny = nyRaw * invN;
          nz = nzRaw * invN;
        }

        let ar = 0.44, ag = 0.43, ab = 0.47;
        let er = 0.0, eg = 0.0, eb = 0.0;
        let reflK = 0.48, specK = 0.55;

        if (mat === 0) {
          if (checkerDark(px, pz) === 1) {
            ar = 0.035; ag = 0.042; ab = 0.068;
          }
        } else if (mat === 1) {
          ar = 0.88; ag = 0.58; ab = 0.30;
          reflK = 0.68; specK = 1.65;
        } else if (mat === 2) {
          ar = 0.12; ag = 0.88; ab = 1.00;
          er = 0.18; eg = 1.25; eb = 1.65;
          reflK = 0.38; specK = 1.30;
        } else {
          ar = 1.00; ag = 0.22; ab = 0.54;
          er = 1.60; eg = 0.26; eb = 0.68;
          reflK = 0.38; specK = 1.30;
        }

        const r2XZ = px * px + pz * pz;
        let sh = 1.0, occ = 1.0;
        if (mat !== 0 || r2XZ < 16.0) {
          sh = softShadow(px + nx * 0.01, py + ny * 0.01, pz + nz * 0.01, lx, ly, lz);
          occ = calcAO(px, py, pz, nx, ny, nz);
        }

        const ndotlRaw = nx * lx + ny * ly + nz * lz;
        const ndotl = ndotlRaw > 0.0 ? ndotlRaw : 0.0;

        const hx = lx - rdx;
        const hy = ly - rdy;
        const hzV = lz - rdz;
        const invH = 1.0 / Math.sqrt(hx * hx + hy * hy + hzV * hzV);
        const nhRaw = (nx * hx + ny * hy + nz * hzV) * invH;
        const nh = nhRaw > 0.0 ? nhRaw : 0.0;
        const sp2 = nh * nh;
        const sp4 = sp2 * sp2;
        const sp8 = sp4 * sp4;
        const sp16 = sp8 * sp8;
        const sp32 = sp16 * sp16;

        const ndotv = clampF64(-(nx * rdx + ny * rdy + nz * rdz), 0.0, 1.0);
        const f1 = 1.0 - ndotv;
        const f2 = f1 * f1;
        const fresnel = f2 * f2 * f1;

        const sunD = ndotl * sh;
        const skyAmb = (0.5 + 0.5 * ny) * occ;

        let lr = ar * (sunD * 1.35 + skyAmb * 0.14) + sp32 * sh * specK * 1.4 + er;
        let lg = ag * (sunD * 1.22 + skyAmb * 0.16) + sp32 * sh * specK * 1.15 + eg;
        let lb = ab * (sunD * 1.05 + skyAmb * 0.28) + sp32 * sh * specK * 0.90 + eb;

        const p1x = -1.38 - px;
        const p1y = 0.72 - py;
        const p1z = 0.65 - pz;
        const d1Sq = p1x * p1x + p1y * p1y + p1z * p1z;
        const invP1 = 1.0 / Math.sqrt(d1Sq + 0.0001);
        const nl1Raw = (nx * p1x + ny * p1y + nz * p1z) * invP1;
        const nl1 = nl1Raw > 0.0 ? nl1Raw : 0.0;
        const att1 = nl1 / (0.28 + d1Sq * 0.72);

        const p2x = 1.42 - px;
        const p2y = 0.68 - py;
        const p2z = 0.55 - pz;
        const d2Sq = p2x * p2x + p2y * p2y + p2z * p2z;
        const invP2 = 1.0 / Math.sqrt(d2Sq + 0.0001);
        const nl2Raw = (nx * p2x + ny * p2y + nz * p2z) * invP2;
        const nl2 = nl2Raw > 0.0 ? nl2Raw : 0.0;
        const att2 = nl2 / (0.28 + d2Sq * 0.72);

        lr += ar * (att1 * 0.22 + att2 * 1.85) + 0.55 * fresnel * occ;
        lg += ag * (att1 * 1.45 + att2 * 0.30) + 0.72 * fresnel * occ;
        lb += ab * (att1 * 1.90 + att2 * 0.75) + 1.15 * fresnel * occ;

        const rdotn = rdx * nx + rdy * ny + rdz * nz;
        const refx = rdx - 2.0 * rdotn * nx;
        const refy = rdy - 2.0 * rdotn * ny;
        const refz = rdz - 2.0 * rdotn * nz;

        const rtSky = clampF64(refy * 0.85 + 0.15, 0.0, 1.0);
        const rayAbs = refy < 0.0 ? -refy : refy;
        const rhz = 1.0 - clampF64(rayAbs * 4.5, 0.0, 1.0);
        const rhz2 = rhz * rhz;
        const rsdRaw = refx * lx + refy * ly + refz * lz;
        const rsd = rsdRaw > 0.0 ? rsdRaw : 0.0;
        const rs2 = rsd * rsd;
        const rs4 = rs2 * rs2;
        const rs8 = rs4 * rs4;
        const rs16 = rs8 * rs8;
        const rs32 = rs16 * rs16;
        const rs64 = rs32 * rs32;
        const rsun = rs8 * 0.18 + rs64 * 1.8;

        let rr = 0.11 * (1.0 - rtSky) + 0.015 * rtSky + 0.34 * rhz2 + 1.35 * rsun;
        let rg = 0.08 * (1.0 - rtSky) + 0.030 * rtSky + 0.15 * rhz2 + 0.88 * rsun;
        let rb = 0.20 * (1.0 - rtSky) + 0.110 * rtSky + 0.22 * rhz2 + 0.52 * rsun;

        if (refy < -0.002) {
          const trFl = -py / refy;
          if (trFl > 0.0 && trFl < 24.0) {
            const rfx = px + refx * trFl;
            const rfz = pz + refz * trFl;
            if (checkerDark(rfx, rfz) === 1) {
              rr = 0.04; rg = 0.05; rb = 0.08;
            } else {
              rr = 0.38; rg = 0.37; rb = 0.40;
            }
          }
        } else {
          const rtcM = clampF64((0.0 - px) * refx + (1.32 - py) * refy + (0.0 - pz) * refz, 0.0, 10.0);
          const rmx = px + refx * rtcM;
          const rmy = py + refy * rtcM - 1.32;
          const rmz = pz + refz * rtcM;
          const rmD2 = rmx * rmx + rmy * rmy + rmz * rmz;
          if (rmD2 < 1.35) {
            const wM = 1.0 - rmD2 / 1.35;
            rr = rr * (1.0 - wM) + 0.92 * wM;
            rg = rg * (1.0 - wM) + 0.62 * wM;
            rb = rb * (1.0 - wM) + 0.34 * wM;
          }
          const rtc1 = clampF64((-1.38 - px) * refx + (0.72 - py) * refy + (0.65 - pz) * refz, 0.0, 10.0);
          const rc1x = px + refx * rtc1 + 1.38;
          const rc1y = py + refy * rtc1 - 0.72;
          const rc1z = pz + refz * rtc1 - 0.65;
          const rg1 = 0.24 / (0.08 + (rc1x * rc1x + rc1y * rc1y + rc1z * rc1z) * 4.2);

          const rtc2 = clampF64((1.42 - px) * refx + (0.68 - py) * refy + (0.55 - pz) * refz, 0.0, 10.0);
          const rc2x = px + refx * rtc2 - 1.42;
          const rc2y = py + refy * rtc2 - 0.68;
          const rc2z = pz + refz * rtc2 - 0.55;
          const rg2 = 0.24 / (0.08 + (rc2x * rc2x + rc2y * rc2y + rc2z * rc2z) * 4.2);

          rr += rg2 * 1.55 + rg1 * 0.12;
          rg += rg1 * 1.25 + rg2 * 0.22;
          rb += rg1 * 1.65 + rg2 * 0.62;
        }

        const rmix = reflK * (0.35 + 0.65 * fresnel);
        lr = lr * (1.0 - rmix) + rr * rmix;
        lg = lg * (1.0 - rmix) + rg * rmix;
        lb = lb * (1.0 - rmix) + rb * rmix;

        const fog = 1.0 / (1.0 + t * t * 0.0055);
        cr = lr * fog + skr * (1.0 - fog);
        cg = lg * fog + skg * (1.0 - fog);
        cb = lb * fog + skb * (1.0 - fog);
      }

      const idx = y * W + x;
      fbR[idx] = (acesGamma(cr + glowR) * 255.0) | 0;
      fbG[idx] = (acesGamma(cg + glowG) * 255.0) | 0;
      fbB[idx] = (acesGamma(cb + glowB) * 255.0) | 0;
    }
  }
}

const fbR = new Uint8Array(N_PIX);
const fbG = new Uint8Array(N_PIX);
const fbB = new Uint8Array(N_PIX);
renderSDF(fbR, fbG, fbB);
let checksum = 0;
for (let i = 0; i < N_PIX; i++) {
  const w = (i % 7) + 1;
  checksum += (fbR[i] * 3 + fbG[i] * 5 + fbB[i] * 7) * w;
}
console.log(checksum);
