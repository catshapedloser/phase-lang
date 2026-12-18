"use strict";

const W = 640;
const H = 360;
const N_PIX = W * H;
const N_TRIS = 3728;
const PI = 3.14159265358979323846;
const TWO_PI = 6.28318530717958647692;

function clampF64(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function acesGamma(x) {
  const cx = x > 0.0 ? x : 0.0;
  const num = cx * (2.51 * cx + 0.03);
  const den = cx * (2.43 * cx + 0.59) + 0.14;
  return Math.sqrt(clampF64(num / den, 0.0, 1.0));
}

function torusPos(u, v) {
  const cu = Math.cos(u), su = Math.sin(u);
  const cv = Math.cos(v), sv = Math.sin(v);
  const rm = 0.26 * (1.0 + 0.13 * Math.cos(6.0 * u) * Math.cos(3.0 * v));
  const rad = 0.96 + rm * cv;
  const px = rad * cu, py = rm * sv, pz = rad * su;
  const cx = Math.cos(0.55), sx = Math.sin(0.55);
  const y1 = py * cx - pz * sx;
  const z1 = py * sx + pz * cx;
  const cy = Math.cos(-0.35), sy = Math.sin(-0.35);
  return [px * cy + z1 * sy, y1 + 1.42, -px * sy + z1 * cy];
}

const v0x = new Float64Array(N_TRIS), v0y = new Float64Array(N_TRIS), v0z = new Float64Array(N_TRIS);
const v1x = new Float64Array(N_TRIS), v1y = new Float64Array(N_TRIS), v1z = new Float64Array(N_TRIS);
const v2x = new Float64Array(N_TRIS), v2y = new Float64Array(N_TRIS), v2z = new Float64Array(N_TRIS);
const matId = new Int32Array(N_TRIS);

let idx = 0;
function pushTri(a, b, c, m) {
  v0x[idx] = a[0]; v0y[idx] = a[1]; v0z[idx] = a[2];
  v1x[idx] = b[0]; v1y[idx] = b[1]; v1z[idx] = b[2];
  v2x[idx] = c[0]; v2y[idx] = c[1]; v2z[idx] = c[2];
  matId[idx++] = m;
}

for (let i = 0; i < 48; i++) {
  const u0 = TWO_PI * (i / 48.0), u1 = TWO_PI * ((i + 1) / 48.0);
  for (let j = 0; j < 24; j++) {
    const v0 = TWO_PI * (j / 24.0), v1 = TWO_PI * ((j + 1) / 24.0);
    const p00 = torusPos(u0, v0), p10 = torusPos(u1, v0);
    const p11 = torusPos(u1, v1), p01 = torusPos(u0, v1);
    pushTri(p00, p01, p11, 2);
    pushTri(p00, p11, p10, 2);
  }
}

function addEllipsoid(su, sv, ox, oy, oz, rx, ry, rz, m) {
  for (let i = 0; i < su; i++) {
    const u0 = TWO_PI * (i / su), u1 = TWO_PI * ((i + 1) / su);
    const cu0 = Math.cos(u0), su0 = Math.sin(u0), cu1 = Math.cos(u1), su1 = Math.sin(u1);
    for (let j = 0; j < sv; j++) {
      const v0 = PI * (j / sv), v1 = PI * ((j + 1) / sv);
      const sv0 = Math.sin(v0), cv0 = Math.cos(v0), sv1 = Math.sin(v1), cv1 = Math.cos(v1);
      const p00 = [ox + rx * sv0 * cu0, oy + ry * cv0, oz + rz * sv0 * su0];
      const p10 = [ox + rx * sv0 * cu1, oy + ry * cv0, oz + rz * sv0 * su1];
      const p11 = [ox + rx * sv1 * cu1, oy + ry * cv1, oz + rz * sv1 * su1];
      const p01 = [ox + rx * sv1 * cu0, oy + ry * cv1, oz + rz * sv1 * su0];
      pushTri(p00, p10, p11, m);
      pushTri(p00, p11, p01, m);
    }
  }
}

addEllipsoid(20, 10, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43, 3);
addEllipsoid(16, 8, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28, 3);
addEllipsoid(16, 8, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26, 4);

const span = 28.8, half = 14.4, step = span / 16.0;
for (let i = 0; i < 16; i++) {
  const x0 = -half + i * step, x1 = x0 + step;
  for (let j = 0; j < 16; j++) {
    const z0 = -half + j * step, z1 = z0 + step;
    const m = ((i + j) % 2 === 0) ? 0 : 1;
    pushTri([x0, 0.0, z0], [x0, 0.0, z1], [x1, 0.0, z1], m);
    pushTri([x0, 0.0, z0], [x1, 0.0, z1], [x1, 0.0, z0], m);
  }
}

const s0x = new Float64Array(N_TRIS), s0y = new Float64Array(N_TRIS), iw0 = new Float64Array(N_TRIS);
const s1x = new Float64Array(N_TRIS), s1y = new Float64Array(N_TRIS), iw1 = new Float64Array(N_TRIS);
const s2x = new Float64Array(N_TRIS), s2y = new Float64Array(N_TRIS), iw2 = new Float64Array(N_TRIS);
const fnx = new Float64Array(N_TRIS), fny = new Float64Array(N_TRIS), fnz = new Float64Array(N_TRIS);
const invArea = new Float64Array(N_TRIS);
const tMinX = new Int32Array(N_TRIS), tMaxX = new Int32Array(N_TRIS);
const tMinY = new Int32Array(N_TRIS), tMaxY = new Int32Array(N_TRIS);
const tValid = new Uint8Array(N_TRIS);
const p0xw = new Float64Array(N_TRIS), p0yw = new Float64Array(N_TRIS), p0zw = new Float64Array(N_TRIS);
const p1xw = new Float64Array(N_TRIS), p1yw = new Float64Array(N_TRIS), p1zw = new Float64Array(N_TRIS);
const p2xw = new Float64Array(N_TRIS), p2yw = new Float64Array(N_TRIS), p2zw = new Float64Array(N_TRIS);

const skrBuf = new Float64Array(N_PIX), skgBuf = new Float64Array(N_PIX), skbBuf = new Float64Array(N_PIX);
const zbuf = new Float64Array(N_PIX);
const fbR = new Uint8Array(N_PIX), fbG = new Uint8Array(N_PIX), fbB = new Uint8Array(N_PIX);

const camX = 0.0, camY = 2.55, camZ = 5.85;
const fx = -camX, fy = 1.15 - camY, fz = -camZ;
const invF = 1.0 / Math.sqrt(fx * fx + fy * fy + fz * fz);
const fwx = fx * invF, fwy = fy * invF, fwz = fz * invF;
const invR = 1.0 / Math.sqrt(fwz * fwz + fwx * fwx);
const rx = -fwz * invR, ry = 0.0, rz = fwx * invR;
const ux = ry * fwz - rz * fwy, uy = rz * fwx - rx * fwz, uz = rx * fwy - ry * fwx;

const width = 640.0, height = 360.0, focal = 1.90;
const projX = focal / (width / height), projY = focal;
const invL = 1.0 / Math.sqrt(0.56 * 0.56 + 0.72 * 0.72 + 0.42 * 0.42);
const lx = 0.56 * invL, ly = 0.72 * invL, lz = 0.42 * invL;

for (let t = 0; t < N_TRIS; t++) {
  const x0 = v0x[t], y0 = v0y[t], z0 = v0z[t];
  const x1 = v1x[t], y1 = v1y[t], z1 = v1z[t];
  const x2 = v2x[t], y2 = v2y[t], z2 = v2z[t];

  const dx0 = x0 - camX, dy0 = y0 - camY, dz0 = z0 - camZ;
  const vx0 = dx0 * rx + dy0 * ry + dz0 * rz, vy0 = dx0 * ux + dy0 * uy + dz0 * uz, vz0 = dx0 * fwx + dy0 * fwy + dz0 * fwz;
  const dx1 = x1 - camX, dy1 = y1 - camY, dz1 = z1 - camZ;
  const vx1 = dx1 * rx + dy1 * ry + dz1 * rz, vy1 = dx1 * ux + dy1 * uy + dz1 * uz, vz1 = dx1 * fwx + dy1 * fwy + dz1 * fwz;
  const dx2 = x2 - camX, dy2 = y2 - camY, dz2 = z2 - camZ;
  const vx2 = dx2 * rx + dy2 * ry + dz2 * rz, vy2 = dx2 * ux + dy2 * uy + dz2 * uz, vz2 = dx2 * fwx + dy2 * fwy + dz2 * fwz;

  if (vz0 > 0.25 && vz1 > 0.25 && vz2 > 0.25) {
    const w0i = 1.0 / vz0, w1i = 1.0 / vz1, w2i = 1.0 / vz2;
    const px0 = (vx0 * projX * w0i * 0.5 + 0.5) * width, py0 = (0.5 - vy0 * projY * w0i * 0.5) * height;
    const px1 = (vx1 * projX * w1i * 0.5 + 0.5) * width, py1 = (0.5 - vy1 * projY * w1i * 0.5) * height;
    const px2 = (vx2 * projX * w2i * 0.5 + 0.5) * width, py2 = (0.5 - vy2 * projY * w2i * 0.5) * height;
    const ar = (px1 - px0) * (py2 - py0) - (py1 - py0) * (px2 - px0);
    if (ar < -1e-6) {
      let mnX = Math.floor(Math.min(px0, px1, px2));
      let mxX = Math.ceil(Math.max(px0, px1, px2));
      let mnY = Math.floor(Math.min(py0, py1, py2));
      let mxY = Math.ceil(Math.max(py0, py1, py2));
      if (mxX >= 0 && mnX < W && mxY >= 0 && mnY < H) {
        if (mnX < 0) mnX = 0; if (mxX >= W) mxX = W - 1;
        if (mnY < 0) mnY = 0; if (mxY >= H) mxY = H - 1;
        const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
        const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
        const nxR = e1y * e2z - e1z * e2y, nyR = e1z * e2x - e1x * e2z, nzR = e1x * e2y - e1y * e2x;
        const fnL = Math.sqrt(nxR * nxR + nyR * nyR + nzR * nzR);
        const invFn = fnL > 1e-12 ? 1.0 / fnL : 1.0 / 1e-12;
        s0x[t] = px0; s0y[t] = py0; iw0[t] = w0i;
        s1x[t] = px1; s1y[t] = py1; iw1[t] = w1i;
        s2x[t] = px2; s2y[t] = py2; iw2[t] = w2i;
        fnx[t] = nxR * invFn; fny[t] = nyR * invFn; fnz[t] = nzR * invFn;
        invArea[t] = 1.0 / ar;
        tMinX[t] = mnX; tMaxX[t] = mxX; tMinY[t] = mnY; tMaxY[t] = mxY;
        p0xw[t] = x0 * w0i; p0yw[t] = y0 * w0i; p0zw[t] = z0 * w0i;
        p1xw[t] = x1 * w1i; p1yw[t] = y1 * w1i; p1zw[t] = z1 * w1i;
        p2xw[t] = x2 * w2i; p2yw[t] = y2 * w2i; p2zw[t] = z2 * w2i;
        tValid[t] = 1;
      }
    }
  }
}

for (let y = 0; y < H; y++) {
  const gy = (1.0 - 2.0 * ((y + 0.5) / height)) / projY;
  const row = y * W;
  for (let x = 0; x < W; x++) {
    const gx = (2.0 * ((x + 0.5) / width) - 1.0) / projX;
    const rdxR = gx * rx + gy * ux + fwx, rdyR = gx * ry + gy * uy + fwy, rdzR = gx * rz + gy * uz + fwz;
    const invRd = 1.0 / Math.sqrt(rdxR * rdxR + rdyR * rdyR + rdzR * rdzR);
    const rdx = rdxR * invRd, rdy = rdyR * invRd, rdz = rdzR * invRd;
    const tSky = clampF64(rdy * 0.85 + 0.15, 0.0, 1.0);
    const hz = 1.0 - clampF64(Math.abs(rdy) * 4.5, 0.0, 1.0);
    const hz2 = hz * hz;
    const sd = Math.max(0.0, rdx * lx + rdy * ly + rdz * lz);
    const s2 = sd * sd, s4 = s2 * s2, s8 = s4 * s4, s16 = s8 * s8, s32 = s16 * s16, s64 = s32 * s32;
    const sunK = s8 * 0.18 + s64 * 1.6;
    const skr = 0.045 * (1.0 - tSky) + 0.008 * tSky + 0.14 * hz2 + 0.85 * sunK;
    const skg = 0.028 * (1.0 - tSky) + 0.014 * tSky + 0.055 * hz2 + 0.52 * sunK;
    const skb = 0.095 * (1.0 - tSky) + 0.055 * tSky + 0.13 * hz2 + 0.30 * sunK;
    const pidx = row + x;
    skrBuf[pidx] = skr; skgBuf[pidx] = skg; skbBuf[pidx] = skb;
    zbuf[pidx] = 1e9;
    fbR[pidx] = (acesGamma(skr) * 255.0) | 0;
    fbG[pidx] = (acesGamma(skg) * 255.0) | 0;
    fbB[pidx] = (acesGamma(skb) * 255.0) | 0;
  }
}

for (let t = 0; t < N_TRIS; t++) {
  if (!tValid[t]) continue;
  const py0 = tMinY[t], py1 = tMaxY[t], px0 = tMinX[t], px1 = tMaxX[t];
  const x0 = s0x[t], y0 = s0y[t], x1 = s1x[t], y1 = s1y[t], x2 = s2x[t], y2 = s2y[t];
  const invA = invArea[t], w0i = iw0[t], w1i = iw1[t], w2i = iw2[t];
  const nx = fnx[t], ny = fny[t], nz = fnz[t];
  const x0w = p0xw[t], y0w = p0yw[t], z0w = p0zw[t];
  const x1w = p1xw[t], y1w = p1yw[t], z1w = p1zw[t];
  const x2w = p2xw[t], y2w = p2yw[t], z2w = p2zw[t];
  const m = matId[t];

  let alR = 0.018, alG = 0.022, alB = 0.042, er = 0.0, eg = 0.0, eb = 0.0, specK = 0.22, rimK = 0.08;
  if (m === 1) { alR = 0.14; alG = 0.15; alB = 0.20; specK = 0.30; rimK = 0.10; }
  else if (m === 2) { alR = 0.78; alG = 0.42; alB = 0.14; specK = 1.90; rimK = 0.55; }
  else if (m === 3) { alR = 0.06; alG = 0.72; alB = 0.92; er = 0.06; eg = 0.58; eb = 0.85; specK = 1.55; rimK = 0.95; }
  else if (m === 4) { alR = 0.88; alG = 0.12; alB = 0.42; er = 0.78; eg = 0.09; eb = 0.36; specK = 1.55; rimK = 0.95; }

  const ndotl = Math.max(0.0, nx * lx + ny * ly + nz * lz);
  const skyAmb = 0.5 + 0.5 * ny;
  const dx21 = x2 - x1, dy21 = y2 - y1, dx02 = x0 - x2, dy02 = y0 - y2, dx10 = x1 - x0, dy10 = y1 - y0;

  for (let y = py0; y <= py1; y++) {
    const pyF = y + 0.5;
    const base0 = dx21 * (pyF - y1), base1 = dx02 * (pyF - y2), base2 = dx10 * (pyF - y0);
    const row = y * W;
    for (let x = px0; x <= px1; x++) {
      const pxF = x + 0.5;
      const w0 = base0 - dy21 * (pxF - x1);
      const w1 = base1 - dy02 * (pxF - x2);
      const w2 = base2 - dy10 * (pxF - x0);
      if (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0) {
        const b0 = w0 * invA, b1 = w1 * invA, b2 = w2 * invA;
        const zView = 1.0 / (b0 * w0i + b1 * w1i + b2 * w2i);
        const pidx = row + x;
        if (zView < zbuf[pidx]) {
          zbuf[pidx] = zView;
          const wx = (b0 * x0w + b1 * x1w + b2 * x2w) * zView;
          const wy = (b0 * y0w + b1 * y1w + b2 * y2w) * zView;
          const wz = (b0 * z0w + b1 * z1w + b2 * z2w) * zView;

          const vvxR = camX - wx, vvyR = camY - wy, vvzR = camZ - wz;
          const invV = 1.0 / Math.sqrt(vvxR * vvxR + vvyR * vvyR + vvzR * vvzR);
          const vvx = vvxR * invV, vvy = vvyR * invV, vvz = vvzR * invV;

          const hx = lx + vvx, hy = ly + vvy, hzV = lz + vvz;
          const invH = 1.0 / Math.sqrt(hx * hx + hy * hy + hzV * hzV);
          const nh = Math.max(0.0, (nx * hx + ny * hy + nz * hzV) * invH);
          const sp2 = nh * nh, sp4 = sp2 * sp2, sp8 = sp4 * sp4, sp16 = sp8 * sp8, sp32 = sp16 * sp16;

          const f1 = 1.0 - clampF64(nx * vvx + ny * vvy + nz * vvz, 0.0, 1.0);
          const f2 = f1 * f1;
          const fresnel = f2 * f2 * f1;

          const p1x = -1.78 - wx, p1y = 0.92 - wy, p1z = 0.72 - wz;
          const d1Sq = p1x * p1x + p1y * p1y + p1z * p1z;
          const att1 = Math.max(0.0, (nx * p1x + ny * p1y + nz * p1z) / Math.sqrt(d1Sq + 0.0001)) / (0.28 + d1Sq * 0.72);

          const p2x = 1.82 - wx, p2y = 0.86 - wy, p2z = 0.58 - wz;
          const d2Sq = p2x * p2x + p2y * p2y + p2z * p2z;
          const att2 = Math.max(0.0, (nx * p2x + ny * p2y + nz * p2z) / Math.sqrt(d2Sq + 0.0001)) / (0.28 + d2Sq * 0.72);

          let lr = alR * (ndotl * 1.15 + skyAmb * 0.12 + att1 * 0.18 + att2 * 2.15) + sp32 * specK * 1.45 + er + rimK * 0.42 * fresnel;
          let lg = alG * (ndotl * 1.02 + skyAmb * 0.14 + att1 * 1.65 + att2 * 0.25) + sp32 * specK * 1.15 + eg + rimK * 0.68 * fresnel;
          let lb = alB * (ndotl * 0.88 + skyAmb * 0.22 + att1 * 2.15 + att2 * 0.72) + sp32 * specK * 0.88 + eb + rimK * 1.05 * fresnel;

          if (m === 0 || m === 1) {
            const fxG = Math.abs(wx / 1.8 - Math.floor(wx / 1.8 + 0.5));
            const fzG = Math.abs(wz / 1.8 - Math.floor(wz / 1.8 + 0.5));
            if (fxG < 0.022 || fzG < 0.022) { lr += 0.025; lg += 0.055; lb += 0.11; }
          }

          const fog = 1.0 / (1.0 + zView * zView * 0.0085);
          const cr = lr * fog + skrBuf[pidx] * (1.0 - fog);
          const cg = lg * fog + skgBuf[pidx] * (1.0 - fog);
          const cb = lb * fog + skbBuf[pidx] * (1.0 - fog);

          fbR[pidx] = (acesGamma(cr) * 255.0) | 0;
          fbG[pidx] = (acesGamma(cg) * 255.0) | 0;
          fbB[pidx] = (acesGamma(cb) * 255.0) | 0;
        }
      }
    }
  }
}

let checksum = 0;
for (let i = 0; i < N_PIX; i++) {
  const w = (i % 7) + 1;
  checksum += (fbR[i] * 3 + fbG[i] * 5 + fbB[i] * 7) * w;
}
console.log(checksum);
