// Wave 9 Track 9A — Zero-Defect Symmetric 6-Language Rosetta Suite (Node.js v26.13.1 Reference)
// Location: benches/multi_lang_gauntlet/node/
// Run: node rosetta_node.mjs <bench> [reps] [warmup]
import { performance } from 'node:perf_hooks';

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x00000100000001b3n;
const MASK64 = 0xffffffffffffffffn;
const _dv = new DataView(new ArrayBuffer(8));

function fnv1a_u64(h, x) {
  return ((h ^ x) * FNV_PRIME) & MASK64;
}
function f64BitsNorm(v) {
  if (v === 0) return 0n;
  _dv.setFloat64(0, v, true);
  return _dv.getBigUint64(0, true);
}
function f32BitsNorm(v) {
  if (v === 0) return 0n;
  _dv.setFloat32(0, v, true);
  return BigInt(_dv.getUint32(0, true));
}
function mix32(x) {
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}
function emitResult(variant, times, chk) {
  times.sort((a, b) => a - b);
  const med = times[(times.length / 2) | 0];
  const mn = times[0];
  const mx = times[times.length - 1];
  const hex = '0x' + chk.toString(16).padStart(16, '0');
  console.log(`RESULT ${variant} ${med.toFixed(4)} ${mn.toFixed(4)} ${mx.toFixed(4)} ${hex} ${times.length}`);
}

// ============================================================================
// R1: 100K-Entity Spatial Physics Swarm Tick (10 ticks)
// ============================================================================
const R1_N = 100000;
const R1_TICKS = 10;
const R1_CELLS = 4096;

class Entity {
  constructor(px, py, pz, vx, vy, vz, mass, hp, flags) {
    this.px = px; this.py = py; this.pz = pz;
    this.vx = vx; this.vy = vy; this.vz = vz;
    this.mass = mass; this.hp = hp;
    this.flags = flags; this.cell = 0;
  }
}

function makeInitR1() {
  const arr = new Array(R1_N);
  for (let i = 0; i < R1_N; i++) {
    const h0 = mix32((i + 1) >>> 0);
    const h1 = mix32((i + 100001) >>> 0);
    const h2 = mix32((i + 200001) >>> 0);
    const h3 = mix32((i + 300001) >>> 0);
    arr[i] = new Entity(
      (h0 & 1023) + ((h0 >>> 10) & 15) * 0.0625,
      ((h0 >>> 14) & 1023) + ((h0 >>> 24) & 15) * 0.0625,
      (h1 & 255) + ((h1 >>> 8) & 15) * 0.0625,
      ((h2 & 63) - 32.0) * 0.25,
      (((h2 >>> 6) & 63) - 32.0) * 0.25,
      (((h2 >>> 12) & 31) - 16.0) * 0.25,
      1.0 + (h3 & 7) * 0.25, 100.0, h3 & 255
    );
  }
  return arr;
}

function runR1Oop(reps, warmup) {
  const DT = 0.015625, DRAG = 0.9921875, VORTEX = 0.03125;
  const REPULSE = 0.0001220703125, GRAV = -0.125, RESTORE_Z = 0.015625;
  const initE = makeInitR1();
  const e = new Array(R1_N);
  for (let i = 0; i < R1_N; i++) e[i] = new Entity(0, 0, 0, 0, 0, 0, 0, 0, 0);
  const grid = new Uint32Array(R1_CELLS);
  const times = [];
  let chk = 0n;

  for (let r = -warmup; r < reps; r++) {
    for (let i = 0; i < R1_N; i++) {
      const s = initE[i], d = e[i];
      d.px = s.px; d.py = s.py; d.pz = s.pz;
      d.vx = s.vx; d.vy = s.vy; d.vz = s.vz;
      d.mass = s.mass; d.hp = s.hp; d.flags = s.flags; d.cell = 0;
    }
    const t0 = performance.now();
    for (let tick = 0; tick < R1_TICKS; tick++) {
      grid.fill(0);
      for (let i = 0; i < R1_N; i++) {
        const ent = e[i];
        const cx = ((ent.px * 0.0625) | 0) & 63;
        const cy = ((ent.py * 0.0625) | 0) & 63;
        const c = (cy << 6) | cx;
        ent.cell = c;
        grid[c]++;
      }
      for (let i = 0; i < R1_N; i++) {
        const ent = e[i];
        const density = grid[ent.cell];
        const dx = ent.px - 512.0;
        const dy = ent.py - 512.0;
        const ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
        const ay = (dx * VORTEX) + ((dy * density) * REPULSE);
        const az = GRAV - (ent.pz * RESTORE_Z);
        let nvx = (ent.vx + (ax * DT)) * DRAG;
        let nvy = (ent.vy + (ay * DT)) * DRAG;
        let nvz = (ent.vz + (az * DT)) * DRAG;
        let npx = ent.px + (nvx * DT);
        let npy = ent.py + (nvy * DT);
        let npz = ent.pz + (nvz * DT);
        if (npx < 0.0) { npx = -npx; nvx = -nvx * 0.5; }
        else if (npx >= 1024.0) { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
        if (npy < 0.0) { npy = -npy; nvy = -nvy * 0.5; }
        else if (npy >= 1024.0) { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
        if (npz < 0.0) { npz = -npz; nvz = -nvz * 0.5; }
        else if (npz >= 256.0) { npz = 512.0 - npz; nvz = -nvz * 0.5; }
        ent.px = npx; ent.py = npy; ent.pz = npz;
        ent.vx = nvx; ent.vy = nvy; ent.vz = nvz;
      }
    }
    const t1 = performance.now();
    if (r >= 0) times.push(t1 - t0);
    if (r === reps - 1) {
      let h = FNV_OFFSET;
      for (let i = 0; i < R1_N; i++) {
        const ent = e[i];
        h = fnv1a_u64(h, f64BitsNorm(ent.px));
        h = fnv1a_u64(h, f64BitsNorm(ent.py));
        h = fnv1a_u64(h, f64BitsNorm(ent.pz));
        h = fnv1a_u64(h, f64BitsNorm(ent.vx));
        h = fnv1a_u64(h, f64BitsNorm(ent.vy));
        h = fnv1a_u64(h, f64BitsNorm(ent.vz));
      }
      for (let c = 0; c < R1_CELLS; c++) h = fnv1a_u64(h, BigInt(grid[c]));
      chk = h;
    }
  }
  emitResult('r1_oop_1t', times, chk);
}

function runR1Soa(reps, warmup) {
  const DT = 0.015625, DRAG = 0.9921875, VORTEX = 0.03125;
  const REPULSE = 0.0001220703125, GRAV = -0.125, RESTORE_Z = 0.015625;
  // Direct TypedArray SoA initialization — zero OOP Entity array allocated!
  const ipx = new Float64Array(R1_N), ipy = new Float64Array(R1_N), ipz = new Float64Array(R1_N);
  const ivx = new Float64Array(R1_N), ivy = new Float64Array(R1_N), ivz = new Float64Array(R1_N);
  for (let i = 0; i < R1_N; i++) {
    const h0 = mix32((i + 1) >>> 0);
    const h1 = mix32((i + 100001) >>> 0);
    const h2 = mix32((i + 200001) >>> 0);
    ipx[i] = (h0 & 1023) + ((h0 >>> 10) & 15) * 0.0625;
    ipy[i] = ((h0 >>> 14) & 1023) + ((h0 >>> 24) & 15) * 0.0625;
    ipz[i] = (h1 & 255) + ((h1 >>> 8) & 15) * 0.0625;
    ivx[i] = ((h2 & 63) - 32.0) * 0.25;
    ivy[i] = (((h2 >>> 6) & 63) - 32.0) * 0.25;
    ivz[i] = (((h2 >>> 12) & 31) - 16.0) * 0.25;
  }
  const px = new Float64Array(R1_N), py = new Float64Array(R1_N), pz = new Float64Array(R1_N);
  const vx = new Float64Array(R1_N), vy = new Float64Array(R1_N), vz = new Float64Array(R1_N);
  const cell = new Uint32Array(R1_N), grid = new Uint32Array(R1_CELLS);
  const times = [];
  let chk = 0n;

  for (let r = -warmup; r < reps; r++) {
    px.set(ipx); py.set(ipy); pz.set(ipz);
    vx.set(ivx); vy.set(ivy); vz.set(ivz);
    const t0 = performance.now();
    for (let tick = 0; tick < R1_TICKS; tick++) {
      grid.fill(0);
      for (let i = 0; i < R1_N; i++) {
        const cx = ((px[i] * 0.0625) | 0) & 63;
        const cy = ((py[i] * 0.0625) | 0) & 63;
        const c = (cy << 6) | cx;
        cell[i] = c;
        grid[c]++;
      }
      for (let i = 0; i < R1_N; i++) {
        const density = grid[cell[i]];
        const dx = px[i] - 512.0;
        const dy = py[i] - 512.0;
        const ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
        const ay = (dx * VORTEX) + ((dy * density) * REPULSE);
        const az = GRAV - (pz[i] * RESTORE_Z);
        let nvx = (vx[i] + (ax * DT)) * DRAG;
        let nvy = (vy[i] + (ay * DT)) * DRAG;
        let nvz = (vz[i] + (az * DT)) * DRAG;
        let npx = px[i] + (nvx * DT);
        let npy = py[i] + (nvy * DT);
        let npz = pz[i] + (nvz * DT);
        if (npx < 0.0) { npx = -npx; nvx = -nvx * 0.5; }
        else if (npx >= 1024.0) { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
        if (npy < 0.0) { npy = -npy; nvy = -nvy * 0.5; }
        else if (npy >= 1024.0) { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
        if (npz < 0.0) { npz = -npz; nvz = -nvz * 0.5; }
        else if (npz >= 256.0) { npz = 512.0 - npz; nvz = -nvz * 0.5; }
        px[i] = npx; py[i] = npy; pz[i] = npz;
        vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
      }
    }
    const t1 = performance.now();
    if (r >= 0) times.push(t1 - t0);
    if (r === reps - 1) {
      let h = FNV_OFFSET;
      for (let i = 0; i < R1_N; i++) {
        h = fnv1a_u64(h, f64BitsNorm(px[i]));
        h = fnv1a_u64(h, f64BitsNorm(py[i]));
        h = fnv1a_u64(h, f64BitsNorm(pz[i]));
        h = fnv1a_u64(h, f64BitsNorm(vx[i]));
        h = fnv1a_u64(h, f64BitsNorm(vy[i]));
        h = fnv1a_u64(h, f64BitsNorm(vz[i]));
      }
      for (let c = 0; c < R1_CELLS; c++) h = fnv1a_u64(h, BigInt(grid[c]));
      chk = h;
    }
  }
  emitResult('r1_soa_1t', times, chk);
}

// ============================================================================
// R2: 4K (4096x4096) 3x3 Stencil Filter + 256-Bin Histogram Analytics
// ============================================================================
const R2_W = 4096, R2_H = 4096, R2_N = R2_W * R2_H;

function runR2(reps, warmup) {
  const img = new Uint8Array(R2_N);
  const out = new Uint8Array(R2_N);
  for (let i = 0; i < R2_N; i++) img[i] = (mix32((i + 0x12345) >>> 0) >>> 16) & 255;
  const hist = new Uint32Array(256);
  const times = [];
  let chk = 0n;

  for (let r = -warmup; r < reps; r++) {
    const t0 = performance.now();
    hist.fill(0);
    for (let x = 0; x < R2_W; x++) {
      const p0 = img[x]; out[x] = p0; hist[p0]++;
      const idxL = (R2_H - 1) * R2_W + x;
      const pL = img[idxL]; out[idxL] = pL; hist[pL]++;
    }
    for (let y = 1; y < R2_H - 1; y++) {
      const row = y * R2_W;
      const b0 = img[row]; out[row] = b0; hist[b0]++;
      const r0 = row - R2_W, r1 = row, r2 = row + R2_W;
      for (let x = 1; x < R2_W - 1; x++) {
        const p00 = img[r0 + x - 1], p01 = img[r0 + x], p02 = img[r0 + x + 1];
        const p10 = img[r1 + x - 1], p11 = img[r1 + x], p12 = img[r1 + x + 1];
        const p20 = img[r2 + x - 1], p21 = img[r2 + x], p22 = img[r2 + x + 1];
        const blur = (p00 + (p01 << 1) + p02 + (p10 << 1) + (p11 << 2) + (p12 << 1) + p20 + (p21 << 1) + p22) >> 4;
        const gx = (p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20);
        const gy = (p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02);
        const edge = ((gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy)) >> 3;
        const v = blur + edge;
        const px = v > 255 ? 255 : v;
        out[row + x] = px;
        hist[px]++;
      }
      const bL = img[row + R2_W - 1]; out[row + R2_W - 1] = bL; hist[bL]++;
    }
    let totalSum = 0n, bright = 0n, cum = 0, medianBin = 255, found = false;
    const half = R2_N / 2;
    for (let b = 0; b < 256; b++) {
      const cnt = hist[b];
      totalSum += BigInt(b) * BigInt(cnt);
      if (b >= 200) bright += BigInt(cnt);
      cum += cnt;
      if (!found && cum >= half) { medianBin = b; found = true; }
    }
    const t1 = performance.now();
    if (r >= 0) times.push(t1 - t0);
    if (r === reps - 1) {
      let h = FNV_OFFSET;
      for (let b = 0; b < 256; b++) h = fnv1a_u64(h, BigInt(hist[b]));
      h = fnv1a_u64(h, totalSum);
      h = fnv1a_u64(h, bright);
      h = fnv1a_u64(h, BigInt(medianBin));
      for (let i = 0; i < R2_N; i += 1021) h = fnv1a_u64(h, BigInt(out[i]));
      chk = h;
    }
  }
  emitResult('r2_1t', times, chk);
}

// ============================================================================
// R3a: ML Dense f32 GEMV (4096x4096) + R3b: Quantized 2-Bit Ternary GEMV
// ============================================================================
const R3_M = 4096, R3_K = 4096, R3_BYTES = R3_K / 4;

function runR3Dense(reps, warmup) {
  const W = new Float32Array(R3_M * R3_K);
  const x = new Float32Array(R3_K);
  const y = new Float32Array(R3_M);
  for (let i = 0; i < R3_M * R3_K; i++) W[i] = (((mix32((i + 7) >>> 0) >>> 20) & 7) - 3) * 0.25;
  for (let c = 0; c < R3_K; c++) x[c] = (((mix32((c + 99991) >>> 0) >>> 20) & 7) - 3) * 0.5;
  const times = [];
  let chk = 0n;

  for (let r = -warmup; r < reps; r++) {
    const t0 = performance.now();
    for (let row = 0; row < R3_M; row++) {
      const off = row * R3_K;
      let s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (let c = 0; c < R3_K; c += 4) {
        s0 += W[off + c] * x[c];
        s1 += W[off + c + 1] * x[c + 1];
        s2 += W[off + c + 2] * x[c + 2];
        s3 += W[off + c + 3] * x[c + 3];
      }
      y[row] = (s0 + s1) + (s2 + s3);
    }
    const t1 = performance.now();
    if (r >= 0) times.push(t1 - t0);
    if (r === reps - 1) {
      let h = FNV_OFFSET;
      for (let row = 0; row < R3_M; row++) h = fnv1a_u64(h, f32BitsNorm(y[row]));
      chk = h;
    }
  }
  emitResult('r3_dense_1t', times, chk);
}

function runR3Ternary(reps, warmup) {
  const Wt = new Uint8Array(R3_M * R3_BYTES);
  const x = new Int32Array(R3_K);
  const y = new Int32Array(R3_M);
  const lut = new Int32Array(R3_BYTES * 256);
  for (let i = 0; i < R3_M * R3_BYTES; i++) Wt[i] = (mix32((i + 31337) >>> 0) >>> 16) & 255;
  for (let c = 0; c < R3_K; c++) x[c] = ((mix32((c + 55555) >>> 0) >>> 16) & 255) - 128;
  const dec = [0, 1, -1, 0];
  const times = [];
  let chk = 0n;

  for (let r = -warmup; r < reps; r++) {
    const t0 = performance.now();
    for (let b = 0; b < R3_BYTES; b++) {
      const x0 = x[b * 4], x1 = x[b * 4 + 1], x2 = x[b * 4 + 2], x3 = x[b * 4 + 3];
      const base = b * 256;
      for (let code = 0; code < 256; code++) {
        lut[base + code] = dec[code & 3] * x0 + dec[(code >> 2) & 3] * x1
          + dec[(code >> 4) & 3] * x2 + dec[(code >> 6) & 3] * x3;
      }
    }
    for (let row = 0; row < R3_M; row++) {
      const off = row * R3_BYTES;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let b = 0; b < R3_BYTES; b += 4) {
        s0 = (s0 + lut[(b << 8) + Wt[off + b]]) | 0;
        s1 = (s1 + lut[((b + 1) << 8) + Wt[off + b + 1]]) | 0;
        s2 = (s2 + lut[((b + 2) << 8) + Wt[off + b + 2]]) | 0;
        s3 = (s3 + lut[((b + 3) << 8) + Wt[off + b + 3]]) | 0;
      }
      y[row] = ((s0 + s1) + (s2 + s3)) | 0;
    }
    const t1 = performance.now();
    if (r >= 0) times.push(t1 - t0);
    if (r === reps - 1) {
      let h = FNV_OFFSET;
      for (let row = 0; row < R3_M; row++) h = fnv1a_u64(h, BigInt(y[row] >>> 0));
      chk = h;
    }
  }
  emitResult('r3_ternary_1t', times, chk);
}

// ============================================================================
// R4: Bitwise Crypto Batch — ChaCha 2xQR + IEEE 802.3 CRC32 (2M blocks)
// ============================================================================
const R4_N = 2000000;

function runR4(reps, warmup) {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i >>> 0;
    for (let k = 0; k < 8; k++) c = (c & 1) ? ((0xedb88320 ^ (c >>> 1)) >>> 0) : (c >>> 1);
    tbl[i] = c;
  }
  const out = new Uint32Array(R4_N);
  const times = [];
  let chk = 0n;

  for (let r = -warmup; r < reps; r++) {
    const t0 = performance.now();
    for (let i = 0; i < R4_N; i++) {
      let a = (Math.imul(i, 0x9e3779b1) + 0x61707865) >>> 0;
      let b = (Math.imul(i, 0x85ebca77) + 0x3320646e) >>> 0;
      let c = (Math.imul(i, 0xc2b2ae3d) + 0x79622d32) >>> 0;
      let d = (Math.imul(i, 0x27d4eb2f) + 0x6b206574) >>> 0;
      for (let round = 0; round < 2; round++) {
        a = (a + b) >>> 0; d = (d ^ a) >>> 0; d = ((d << 16) | (d >>> 16)) >>> 0;
        c = (c + d) >>> 0; b = (b ^ c) >>> 0; b = ((b << 12) | (b >>> 20)) >>> 0;
        a = (a + b) >>> 0; d = (d ^ a) >>> 0; d = ((d << 8) | (d >>> 24)) >>> 0;
        c = (c + d) >>> 0; b = (b ^ c) >>> 0; b = ((b << 7) | (b >>> 25)) >>> 0;
      }
      let crc = 0xffffffff;
      crc = (crc >>> 8) ^ tbl[(crc ^ (a & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((a >>> 8) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((a >>> 16) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((a >>> 24) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ (b & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((b >>> 8) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((b >>> 16) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((b >>> 24) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ (c & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((c >>> 8) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((c >>> 16) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((c >>> 24) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ (d & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((d >>> 8) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((d >>> 16) & 0xff)) & 0xff];
      crc = (crc >>> 8) ^ tbl[(crc ^ ((d >>> 24) & 0xff)) & 0xff];
      out[i] = (crc ^ 0xffffffff) >>> 0;
    }
    const t1 = performance.now();
    if (r >= 0) times.push(t1 - t0);
    if (r === reps - 1) {
      let h = FNV_OFFSET;
      for (let i = 0; i < R4_N; i++) h = fnv1a_u64(h, BigInt(out[i]));
      chk = h;
    }
  }
  emitResult('r4_1t_lut', times, chk);
}

const bench = process.argv[2];
const reps = process.argv[3] ? parseInt(process.argv[3], 10) : 7;
const warmup = process.argv[4] ? parseInt(process.argv[4], 10) : 3;
if (bench === 'r1_oop_1t') runR1Oop(reps, warmup);
else if (bench === 'r1_soa_1t') runR1Soa(reps, warmup);
else if (bench === 'r2_1t') runR2(reps, warmup);
else if (bench === 'r3_dense_1t') runR3Dense(reps, warmup);
else if (bench === 'r3_ternary_1t') runR3Ternary(reps, warmup);
else if (bench === 'r4_1t_lut') runR4(reps, warmup);
else { console.error(`Unknown bench: ${bench}`); process.exit(1); }
