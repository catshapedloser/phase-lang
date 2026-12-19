'use strict';

const WIDTH = 512;
const HEIGHT = 256;
const N_PIXELS = WIDTH * HEIGHT;
const RGB_LEN = N_PIXELS * 3;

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

function smoothstepF64(edge0, edge1, x) {
  const t = clampF64((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

function smoothWave(t) {
  const f = t - Math.floor(t);
  const u = f < 0.5 ? f * 2.0 : (1.0 - f) * 2.0;
  return u * u * (3.0 - 2.0 * u) * 2.0 - 1.0;
}

function hash2d(ix, iz) {
  let h0 = (Math.imul(ix | 0, 374761393) + Math.imul(iz | 0, 668265263)) | 0;
  let h1 = Math.imul(h0 ^ (h0 >>> 13), 1274126177) | 0;
  let h2 = ((h1 ^ (h1 >>> 16)) >>> 0) & 16777215;
  return h2 * (1.0 / 16777216.0);
}

function valueNoise(x, z) {
  const fxFloor = Math.floor(x);
  const fzFloor = Math.floor(z);
  const ix = fxFloor | 0;
  const iz = fzFloor | 0;
  const fx = x - fxFloor;
  const fz = z - fzFloor;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uz = fz * fz * (3.0 - 2.0 * fz);

  const a = hash2d(ix, iz);
  const b = hash2d(ix + 1, iz);
  const c = hash2d(ix, iz + 1);
  const d = hash2d(ix + 1, iz + 1);

  const ab = a + (b - a) * ux;
  const cd = c + (d - c) * ux;
  return ab + (cd - ab) * uz;
}

function fbm4(x, z) {
  let sum = 0.0;
  let amp = 0.50;
  let freq = 1.0;
  for (let i = 0; i < 4; i++) {
    sum += amp * valueNoise(x * freq, z * freq);
    freq *= 2.03;
    amp *= 0.48;
  }
  return sum;
}

function terrainH(x, z) {
  const cx = 1.15 * smoothWave(z * 0.095 + 0.18) + 0.35 * smoothWave(z * 0.21 - 0.10);
  const dRiver = absF64(x - cx);
  const canyonWall = smoothstepF64(0.55, 3.65, dRiver);
  const n = fbm4(x * 0.42 + 11.7, z * 0.42 + 5.3);
  const ridge = 1.0 - absF64(n * 2.0 - 1.0);
  const ridge2 = ridge * ridge;

  const plateau = smoothstepF64(0.25, 0.85, canyonWall);
  const distRise = smoothstepF64(4.0, 26.0, z);
  const hBase = 0.10 + canyonWall * 1.45 + plateau * 0.55;
  const hDetail = (0.38 + canyonWall * 0.92 + distRise * 1.65) * (0.55 * n + 0.45 * ridge2);
  const hPeaks = distRise * canyonWall * 1.25 * ridge2;
  return hBase + hDetail + hPeaks;
}

function waterRipple(x, z) {
  const w1 = smoothWave(x * 1.4 + z * 0.9);
  const w2 = smoothWave(x * 2.3 - z * 2.1 + 0.31);
  return (w1 * 0.65 + w2 * 0.35) * 0.0038;
}

function acesGamma(x) {
  const cx = x > 0.0 ? x : 0.0;
  const num = cx * (2.51 * cx + 0.03);
  const den = cx * (2.43 * cx + 0.59) + 0.14;
  const mapped = clampF64(num / den, 0.0, 1.0);
  return Math.sqrt(mapped);
}

function renderPbrTerrain(rgb) {
  const waterY = 0.46;

  const rox = 0.10;
  const roy = 2.18;
  const roz = -1.60;

  const fx = 0.02;
  const fy = -0.09;
  const fz = 0.995;
  const invF = 1.0 / Math.sqrt(fx * fx + fy * fy + fz * fz);
  const fwdx = fx * invF;
  const fwdy = fy * invF;
  const fwdz = fz * invF;

  const invRx = 1.0 / Math.sqrt(fwdz * fwdz + fwdx * fwdx);
  const rgtX = fwdz * invRx;
  const rgtY = 0.0;
  const rgtZ = -fwdx * invRx;

  const upX = fwdy * rgtZ - fwdz * rgtY;
  const upY = fwdz * rgtX - fwdx * rgtZ;
  const upZ = fwdx * rgtY - fwdy * rgtX;

  const lxRaw = 0.62;
  const lyRaw = 0.34;
  const lzRaw = 0.71;
  const invL = 1.0 / Math.sqrt(lxRaw * lxRaw + lyRaw * lyRaw + lzRaw * lzRaw);
  const lx = lxRaw * invL;
  const ly = lyRaw * invL;
  const lz = lzRaw * invL;

  const invW = 1.0 / WIDTH;
  const invH = 1.0 / HEIGHT;
  const aspect = WIDTH * invH;
  const pi = 3.14159265358979323846;

  for (let idx = 0; idx < N_PIXELS; idx++) {
    const pyI = (idx / WIDTH) | 0;
    const pxI = idx - pyI * WIDTH;

    const u = ((pxI + 0.5) * invW * 2.0 - 1.0) * aspect * 0.72;
    const v = (1.0 - (pyI + 0.5) * invH * 2.0) * 0.72;

    const rdxR = fwdx + rgtX * u + upX * v;
    const rdyR = fwdy + rgtY * u + upY * v;
    const rdzR = fwdz + rgtZ * u + upZ * v;
    const invRd = 1.0 / Math.sqrt(rdxR * rdxR + rdyR * rdyR + rdzR * rdzR);
    const rdx = rdxR * invRd;
    const rdy = rdyR * invRd;
    const rdz = rdzR * invRd;

    const skyT = clampF64(rdy * 1.15 + 0.08, 0.0, 1.0);
    const hz = 1.0 - clampF64(absF64(rdy) * 3.8, 0.0, 1.0);
    const hz2 = hz * hz;
    const sdotRaw = rdx * lx + rdy * ly + rdz * lz;
    const sdot = sdotRaw > 0.0 ? sdotRaw : 0.0;
    const s2 = sdot * sdot;
    const s4 = s2 * s2;
    const s8 = s4 * s4;
    const s16 = s8 * s8;
    const s64 = s16 * s16 * s16 * s16;

    const skr = lerpF64(0.42, 0.06, skyT) + 0.58 * hz2 + 0.35 * s8 + 2.80 * s64;
    const skg = lerpF64(0.32, 0.14, skyT) + 0.30 * hz2 + 0.22 * s8 + 1.85 * s64;
    const skb = lerpF64(0.36, 0.34, skyT) + 0.12 * hz2 + 0.09 * s8 + 0.72 * s64;

    let t = 0.65;
    let tPrev = 0.65;
    let hit = false;
    for (let step = 0; step < 28; step++) {
      const px = rox + rdx * t;
      const py = roy + rdy * t;
      const pz = roz + rdz * t;
      const h = terrainH(px, pz);
      const surf = h > waterY ? h : waterY;
      if (py <= surf) {
        hit = true;
        break;
      }
      tPrev = t;
      const diff = py - surf;
      let dt = 0.22 + t * 0.055;
      if (diff > 0.18) {
        const cand = diff * 0.52;
        if (cand > dt) dt = cand;
      }
      if (dt > 1.85) dt = 1.85;
      t += dt;
      if (t > 28.0) break;
    }

    let cr = skr;
    let cg = skg;
    let cb = skb;

    if (hit) {
      let tLo = tPrev;
      let tHi = t;
      for (let r = 0; r < 3; r++) {
        const tm = 0.5 * (tLo + tHi);
        const mpx = rox + rdx * tm;
        const mpy = roy + rdy * tm;
        const mpz = roz + rdz * tm;
        const mh = terrainH(mpx, mpz);
        const msurf = mh > waterY ? mh : waterY;
        if (mpy <= msurf) {
          tHi = tm;
        } else {
          tLo = tm;
        }
      }
      t = tHi;
      const px = rox + rdx * t;
      const pz = roz + rdz * t;
      const h = terrainH(px, pz);
      const isWater = h <= waterY + 0.002;
      const py = isWater ? waterY : h;

      let nx = 0.0, ny = 1.0, nz = 0.0;
      let ar = 0.0, ag = 0.0, ab = 0.0;
      let rough = 0.72, metallic = 0.0;

      if (isWater) {
        const epsW = 0.04;
        const wx0 = waterRipple(px - epsW, pz);
        const wx1 = waterRipple(px + epsW, pz);
        const wz0 = waterRipple(px, pz - epsW);
        const wz1 = waterRipple(px, pz + epsW);
        const wnx = wx0 - wx1;
        const wny = 2.0 * epsW;
        const wnz = wz0 - wz1;
        const invWn = 1.0 / Math.sqrt(wnx * wnx + wny * wny + wnz * wnz);
        nx = wnx * invWn;
        ny = wny * invWn;
        nz = wnz * invWn;

        ar = 0.03;
        ag = 0.11;
        ab = 0.16;
        rough = 0.09;
        metallic = 0.02;
      } else {
        const eps = 0.018 + t * 0.0025;
        const hx0 = terrainH(px - eps, pz);
        const hx1 = terrainH(px + eps, pz);
        const hz0 = terrainH(px, pz - eps);
        const hz1 = terrainH(px, pz + eps);
        const gnx = hx0 - hx1;
        const gny = 2.0 * eps;
        const gnz = hz0 - hz1;
        const invGn = 1.0 / Math.sqrt(gnx * gnx + gny * gny + gnz * gnz);
        nx = gnx * invGn;
        ny = gny * invGn;
        nz = gnz * invGn;

        const strata = smoothWave(py * 4.5 + valueNoise(px * 0.9, pz * 0.9) * 0.7) * 0.5 + 0.5;
        const sandK = 1.0 - smoothstepF64(waterY + 0.02, waterY + 0.24, py);
        const cliffK = smoothstepF64(0.84, 0.56, ny);
        const snowK = smoothstepF64(1.95, 2.55, py) * smoothstepF64(0.50, 0.80, ny);
        const mossK = smoothstepF64(0.76, 0.92, ny)
          * smoothstepF64(waterY + 0.18, waterY + 0.55, py)
          * (1.0 - smoothstepF64(1.35, 1.85, py));

        ar = lerpF64(0.36, 0.62, strata);
        ag = lerpF64(0.18, 0.34, strata);
        ab = lerpF64(0.12, 0.20, strata);
        rough = lerpF64(0.82, 0.68, strata);

        const vein = smoothstepF64(0.82, 0.96, strata) * (1.0 - cliffK * 0.5);
        ar = lerpF64(ar, 0.82, vein * 0.45);
        ag = lerpF64(ag, 0.58, vein * 0.45);
        ab = lerpF64(ab, 0.26, vein * 0.45);
        metallic = vein * 0.38;
        rough = lerpF64(rough, 0.32, vein * 0.55);

        ar = lerpF64(ar, 0.18, cliffK * 0.72);
        ag = lerpF64(ag, 0.15, cliffK * 0.72);
        ab = lerpF64(ab, 0.14, cliffK * 0.72);
        rough = lerpF64(rough, 0.88, cliffK * 0.5);

        ar = lerpF64(ar, 0.16, mossK * 0.65);
        ag = lerpF64(ag, 0.27, mossK * 0.65);
        ab = lerpF64(ab, 0.12, mossK * 0.65);

        ar = lerpF64(ar, 0.29, sandK);
        ag = lerpF64(ag, 0.23, sandK);
        ab = lerpF64(ab, 0.16, sandK);
        rough = lerpF64(rough, 0.45, sandK);

        ar = lerpF64(ar, 0.88, snowK);
        ag = lerpF64(ag, 0.90, snowK);
        ab = lerpF64(ab, 0.94, snowK);
        rough = lerpF64(rough, 0.42, snowK);
        metallic = lerpF64(metallic, 0.0, snowK);
      }

      let shadow = 1.0;
      let st = 0.22;
      for (let s = 0; s < 4; s++) {
        const sx = px + lx * st;
        const sy = py + ly * st;
        const sz = pz + lz * st;
        const sh = terrainH(sx, sz);
        const gap = sy - sh;
        if (gap < 0.01) {
          shadow = 0.16;
          break;
        }
        const cand = 2.6 * gap / st;
        if (cand < shadow) shadow = cand;
        st += 0.48 + s * 0.35;
      }
      shadow = clampF64(shadow, 0.16, 1.0);

      const vx = -rdx;
      const vy = -rdy;
      const vz = -rdz;
      const hxR = vx + lx;
      const hyR = vy + ly;
      const hzR = vz + lz;
      const invHVec = 1.0 / Math.sqrt(hxR * hxR + hyR * hyR + hzR * hzR + 1e-12);
      const hx = hxR * invHVec;
      const hy = hyR * invHVec;
      const hzV = hzR * invHVec;

      const ndlRaw = nx * lx + ny * ly + nz * lz;
      const ndl = ndlRaw > 0.0 ? ndlRaw : 0.0;
      const ndvRaw = nx * vx + ny * vy + nz * vz;
      const ndv = ndvRaw > 0.001 ? ndvRaw : 0.001;
      const ndhRaw = nx * hx + ny * hy + nz * hzV;
      const ndh = ndhRaw > 0.0 ? ndhRaw : 0.0;
      const hdv = clampF64(hx * vx + hy * vy + hzV * vz, 0.0, 1.0);

      const a = rough * rough;
      const a2 = a * a;
      const denomD = ndh * ndh * (a2 - 1.0) + 1.0;
      const ndf = a2 / (pi * denomD * denomD + 1e-12);

      const kG = (rough + 1.0) * (rough + 1.0) * 0.125;
      const g1v = ndv / (ndv * (1.0 - kG) + kG);
      const g1l = ndl / (ndl * (1.0 - kG) + kG);
      const geom = g1v * g1l;

      const f0r = lerpF64(0.04, ar, metallic);
      const f0g = lerpF64(0.04, ag, metallic);
      const f0b = lerpF64(0.04, ab, metallic);
      const omh = 1.0 - hdv;
      const omh2 = omh * omh;
      const fresK = omh2 * omh2 * omh;
      const fr = f0r + (1.0 - f0r) * fresK;
      const fg = f0g + (1.0 - f0g) * fresK;
      const fb = f0b + (1.0 - f0b) * fresK;

      const specScale = (ndf * geom) / (4.0 * ndv * ndl + 0.001);
      const kdr = (1.0 - fr) * (1.0 - metallic) / pi;
      const kdg = (1.0 - fg) * (1.0 - metallic) / pi;
      const kdb = (1.0 - fb) * (1.0 - metallic) / pi;

      const sunR = 4.10;
      const sunG = 2.65;
      const sunB = 1.45;

      let lr = (kdr * ar + fr * specScale) * sunR * ndl * shadow;
      let lg = (kdg * ag + fg * specScale) * sunG * ndl * shadow;
      let lb = (kdb * ab + fb * specScale) * sunB * ndl * shadow;

      const hemi = ny * 0.5 + 0.5;
      lr += ar * lerpF64(0.16, 0.22, hemi);
      lg += ag * lerpF64(0.10, 0.20, hemi);
      lb += ab * lerpF64(0.08, 0.30, hemi);

      if (isWater) {
        const rdn = rdx * nx + rdy * ny + rdz * nz;
        const rfx = rdx - 2.0 * rdn * nx;
        const rfy = rdy - 2.0 * rdn * ny;
        const rfz = rdz - 2.0 * rdn * nz;
        const rt = clampF64(rfy * 1.1 + 0.08, 0.0, 1.0);
        const rhz = 1.0 - clampF64(absF64(rfy) * 3.8, 0.0, 1.0);
        const rsdR = rfx * lx + rfy * ly + rfz * lz;
        const rsd = rsdR > 0.0 ? rsdR : 0.0;
        const rs2 = rsd * rsd;
        const rs4 = rs2 * rs2;
        const rs8 = rs4 * rs4;
        const rs16 = rs8 * rs8;
        const rs64 = rs16 * rs16 * rs16 * rs16;

        const refR = lerpF64(0.42, 0.06, rt) + 0.58 * rhz * rhz + 2.6 * rs64;
        const refG = lerpF64(0.32, 0.14, rt) + 0.30 * rhz * rhz + 1.7 * rs64;
        const refB = lerpF64(0.36, 0.34, rt) + 0.12 * rhz * rhz + 0.65 * rs64;

        const omv = 1.0 - ndv;
        const omv2 = omv * omv;
        const wFres = 0.06 + 0.88 * (omv2 * omv2 * omv);
        lr = lerpF64(lr, refR, wFres);
        lg = lerpF64(lg, refG, wFres);
        lb = lerpF64(lb, refB, wFres);
      }

      const fog = 1.0 / (1.0 + t * t * 0.0042);
      const fogR = lerpF64(0.42, 0.58, sdot);
      const fogG = lerpF64(0.32, 0.40, sdot);
      const fogB = lerpF64(0.36, 0.28, sdot);
      cr = lerpF64(fogR, lr, fog);
      cg = lerpF64(fogG, lg, fog);
      cb = lerpF64(fogB, lb, fog);
    }

    const gr = acesGamma(cr);
    const gg = acesGamma(cg);
    const gb = acesGamma(cb);

    const ri = clampF64(gr * 255.0 + 0.5, 0.0, 255.0) | 0;
    const gi = clampF64(gg * 255.0 + 0.5, 0.0, 255.0) | 0;
    const bi = clampF64(gb * 255.0 + 0.5, 0.0, 255.0) | 0;

    const base = idx * 3;
    rgb[base] = ri;
    rgb[base + 1] = gi;
    rgb[base + 2] = bi;
  }
}

const rgb = new Uint8Array(RGB_LEN);
renderPbrTerrain(rgb);

let checksum = 0n;
for (let idx = 0; idx < N_PIXELS; idx++) {
  const base = idx * 3;
  const r = rgb[base];
  const g = rgb[base + 1];
  const b = rgb[base + 2];
  const w = (idx % 251) + 1;
  checksum += BigInt((r * 3 + g * 5 + b * 7) * w);
}

console.log(checksum.toString());
