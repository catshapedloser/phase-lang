'use strict';

const f32 = Math.fround;

function clamp01(x) {
  const a = x < 0.0 ? 0.0 : x;
  return a > 1.0 ? 1.0 : a;
}

const width = 1280;
const height = 720;
const totalPx = width * height;
const lutLen = 64;
const frames = 20;

const nx = new Float32Array(totalPx);
const ny = new Float32Array(totalPx);
const nz = new Float32Array(totalPx);
const rough = new Float32Array(totalPx);
const metal = new Float32Array(totalPx);
const shadow = new Float32Array(totalPx);
const matId = new Uint32Array(totalPx);
const outRgb = new Float32Array(totalPx);

const ambientLut = new Float32Array(lutLen);
const diffuseLut = new Float32Array(lutLen);
const specLut = new Float32Array(lutLen);

for (let m = 0; m < lutLen; m++) {
  const mf = f32(m * 0.015625);
  ambientLut[m] = f32(f32(0.04) + f32(mf * f32(0.08)));
  diffuseLut[m] = f32(f32(0.25) + f32(mf * f32(0.65)));
  specLut[m] = f32(f32(0.50) + f32(mf * f32(0.48)));
}

const c035 = f32(0.35);
const c005 = f32(0.05);
const c00001 = f32(0.0001);
const c012 = f32(0.12);
const c0025 = f32(0.025);
const c085 = f32(0.85);
const c010 = f32(0.10);
const cPi = f32(3.14159265);
const c0001 = f32(0.001);
const c002 = f32(0.02);

for (let i = 0; i < totalPx; i++) {
  const x = i % width;
  const y = (i / width) | 0;
  const fx = f32(f32(f32(x / width) * 2.0) - 1.0);
  const fy = f32(f32(f32(y / height) * 2.0) - 1.0);
  const z2 = f32(f32(1.0 - f32(f32(fx * fx) * c035)) - f32(f32(fy * fy) * c035));
  const fz = z2 > c005 ? z2 : c005;
  const invLen = f32(1.0 / f32(f32(f32(fx * fx) + f32(fy * fy)) + f32(f32(fz * fz) + c00001)));
  nx[i] = f32(fx * invLen);
  ny[i] = f32(fy * invLen);
  nz[i] = f32(fz * invLen);
  rough[i] = f32(c012 + f32(((x + y) & 31) * c0025));
  metal[i] = ((x ^ y) & 3) === 0 ? c085 : c010;
  shadow[i] = ((x * 7 + y * 13) & 15) < 4 ? 0.0 : 1.0;
  matId[i] = (x * 3 + y * 5) & 63;
}

let totalChk = 0;
for (let f = 0; f < frames; f++) {
  const ff = f32(f * f32(0.04));
  const lx = f32(f32(0.577) - f32(ff * f32(0.2)));
  const ly = f32(f32(0.577) + f32(ff * f32(0.1)));
  const lz = f32(0.577);
  const hx = f32(lx * 0.5);
  const hy = f32(ly * 0.5);
  const hz = f32(f32(lz + 1.0) * 0.5);

  for (let i = 0; i < totalPx; i++) {
    const nxi = nx[i], nyi = ny[i], nzi = nz[i];
    const ndotl = clamp01(f32(f32(f32(nxi * lx) + f32(nyi * ly)) + f32(nzi * lz)));
    const ndoth = clamp01(f32(f32(f32(nxi * hx) + f32(nyi * hy)) + f32(nzi * hz)));
    const rgh = rough[i];
    const met = metal[i];
    const shd = shadow[i];
    const mid = matId[i];

    const a2 = f32(rgh * rgh);
    const denom = f32(f32(f32(ndoth * ndoth) * f32(a2 - 1.0)) + 1.0);
    const specTerm = f32(a2 / f32(f32(f32(denom * denom) * cPi) + c0001));

    let matGain;
    if (shd < 0.5) {
      matGain = ambientLut[mid & 63];
    } else if (met > 0.5) {
      matGain = specLut[mid & 63];
    } else {
      matGain = diffuseLut[mid & 63];
    }
    outRgb[i] = f32(f32(matGain * f32(ndotl + f32(specTerm * c035))) + c002);
  }

  for (let p = 0; p < totalPx; p += 997) {
    totalChk += Math.trunc(f32(outRgb[p] * 1000.0));
  }
}

console.log(totalChk);
