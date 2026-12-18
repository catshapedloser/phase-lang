'use strict';

const f32 = Math.fround;
const w = 512;
const h = 512;
const nrays = w * h;
const nboxes = 128;

const minX = new Float32Array(nboxes);
const minY = new Float32Array(nboxes);
const minZ = new Float32Array(nboxes);
const maxX = new Float32Array(nboxes);
const maxY = new Float32Array(nboxes);
const maxZ = new Float32Array(nboxes);
const hitDepth = new Float64Array(nrays);

for (let b = 0; b < nboxes; b++) {
  const bx = f32(f32((b & 7) - 3.5) * f32(2.2));
  const by = f32(f32(((b >> 3) & 3) - 1.5) * f32(2.2));
  const bz = f32(f32(((b >> 5) & 3) * 3.0) + 6.0);
  minX[b] = f32(bx - 0.75);
  minY[b] = f32(by - 0.75);
  minZ[b] = f32(bz - 0.75);
  maxX[b] = f32(bx + 0.75);
  maxY[b] = f32(by + 0.75);
  maxZ[b] = f32(bz + 0.75);
}

const invZ = f32(1.0 / 1.5);

for (let py = 0; py < h; py++) {
  const dyBase = f32(f32(f32(py / 512.0) * 2.0) - 1.0);
  const invY = (dyBase > -0.0001 && dyBase < 0.0001) ? 10000.0 : f32(1.0 / dyBase);
  const rowOff = py * w;

  for (let px = 0; px < w; px++) {
    const dx = f32(f32(f32(px / 512.0) * 2.0) - 1.0);
    const invX = (dx > -0.0001 && dx < 0.0001) ? 10000.0 : f32(1.0 / dx);

    let bestT = 1000.0;
    let hits = 0;

    for (let b = 0; b < nboxes; b++) {
      const tx1 = f32(minX[b] * invX);
      const tx2 = f32(maxX[b] * invX);
      const txmin = tx1 < tx2 ? tx1 : tx2;
      const txmax = tx1 > tx2 ? tx1 : tx2;

      const ty1 = f32(minY[b] * invY);
      const ty2 = f32(maxY[b] * invY);
      const tymin = ty1 < ty2 ? ty1 : ty2;
      const tymax = ty1 > ty2 ? ty1 : ty2;

      const tz1 = f32(minZ[b] * invZ);
      const tz2 = f32(maxZ[b] * invZ);
      const tzmin = tz1 < tz2 ? tz1 : tz2;
      const tzmax = tz1 > tz2 ? tz1 : tz2;

      const t0 = txmin > tymin ? txmin : tymin;
      const tEnter = t0 > tzmin ? t0 : tzmin;
      const t1 = txmax < tymax ? txmax : tymax;
      const tExit = t1 < tzmax ? t1 : tzmax;

      if (tExit >= tEnter && tExit > 0.0 && tEnter < bestT) {
        bestT = tEnter > 0.0 ? tEnter : tExit;
        hits += 1;
      }
    }
    hitDepth[rowOff + px] = hits * 1000 + Math.trunc(f32(bestT * 10.0));
  }
}

let chk = 0;
for (let i = 0; i < nrays; i++) {
  chk += hitDepth[i];
}
console.log(chk);
