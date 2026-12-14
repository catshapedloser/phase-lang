// ============================================================================
// PhaseCraft — Track 10B Flagship Demo 7 BEFORE Reference (Node.js V8 OOP)
// Realistic JS/TS voxel engine OOP baseline (Map of Chunk objects, array of
// Mob objects, single-threaded BFS + greedy meshing) verifying exact 5-hash
// parity with C++20 OOP and Phase/Rust AFTER!
// ============================================================================
import { performance } from "node:perf_hooks";

const CX = 32, CZ = 32, N_CHUNKS = CX * CZ;
const CW = 16, CH = 64, CD = 16, CHUNK_VOL = CW * CH * CD;
const WX = CX * CW, WY = CH, WZ = CZ * CD, SEA_LEVEL = 18;
const N_MOBS = 32768;
const WARMUP_FRAMES = 8, TIMED_FRAMES = 64, TOTAL_FRAMES = WARMUP_FRAMES + TIMED_FRAMES;

const BLK_AIR = 0, BLK_GRASS = 1, BLK_DIRT = 2, BLK_STONE = 3, BLK_OAK_LOG = 4;
const BLK_LEAVES = 5, BLK_WATER = 6, BLK_LAVA = 7, BLK_TORCH = 8, BLK_TNT = 9;
const BLK_BEDROCK = 10, BLK_SAND = 11, BLK_SCORCHED = 12, BLK_SNOW = 13;

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x00000100000001b3n;
const MASK64 = 0xffffffffffffffffn;

function mix32(x) {
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}

function fnv1a_u64(h, x) {
  return ((h ^ x) * FNV_PRIME) & MASK64;
}

const f32buf = new ArrayBuffer(4);
const f32v = new Float32Array(f32buf);
const u32v = new Uint32Array(f32buf);
function f32_bits(v) {
  const f = Math.fround(v);
  if (f === 0) return 0;
  f32v[0] = f;
  return u32v[0];
}

function isOpaque(b) {
  return b === BLK_GRASS || b === BLK_DIRT || b === BLK_STONE || b === BLK_OAK_LOG ||
         b === BLK_LAVA || b === BLK_TNT || b === BLK_BEDROCK || b === BLK_SAND ||
         b === BLK_SCORCHED || b === BLK_SNOW;
}
function isWalkable(b) {
  return b === BLK_GRASS || b === BLK_DIRT || b === BLK_STONE || b === BLK_SAND ||
         b === BLK_SCORCHED || b === BLK_SNOW || b === BLK_BEDROCK || b === BLK_TNT ||
         b === BLK_WATER || b === BLK_LAVA;
}
function lightAtten(b) {
  if (b === BLK_AIR || b === BLK_TORCH) return 1;
  if (b === BLK_LEAVES || b === BLK_WATER) return 2;
  return 16;
}
function blockEmissive(b) {
  return b === BLK_LAVA ? 15 : (b === BLK_TORCH ? 14 : 0);
}

function hash2i(ix, iz, seed) {
  const h = mix32((Math.imul(ix, 374761393) ^ Math.imul(iz, 668265263) ^ Math.imul(seed, 0x9e3779b9)) >>> 0);
  return h & 0x3ff;
}
function smoothI(t, shift) {
  const s = 1 << shift;
  return (t * t * (3 * s - 2 * t)) >> (2 * shift);
}
function valueNoise2d(x, z, shift, seed) {
  const mask = (1 << shift) - 1;
  const x0 = x >> shift, z0 = z >> shift;
  const fx = smoothI(x & mask, shift);
  const fz = smoothI(z & mask, shift);
  const v00 = hash2i(x0, z0, seed);
  const v10 = hash2i(x0 + 1, z0, seed);
  const v01 = hash2i(x0, z0 + 1, seed);
  const v11 = hash2i(x0 + 1, z0 + 1, seed);
  const a = v00 + (((v10 - v00) * fx) >> shift);
  const b = v01 + (((v11 - v01) * fx) >> shift);
  return a + (((b - a) * fz) >> shift);
}
function truncDiv(a, b) { return (a / b) | 0; }

function terrainHeight(wx, wz) {
  const x = wx | 0, z = wz | 0;
  const n0 = valueNoise2d(x, z, 6, 101);
  const n1 = valueNoise2d(x, z, 5, 202);
  const n2 = valueNoise2d(x, z, 4, 303);
  let h = 11 + ((n0 * 18 + n1 * 9 + n2 * 4) >> 10);

  const ldx = x - 242, ldz = z - 260;
  const lakeD2 = ldx * ldx + truncDiv(ldz * ldz * 2, 3);
  if (lakeD2 < 380) h -= truncDiv((380 - lakeD2) * 11, 380);

  const mdx = x - 250, mdz = z - 245;
  const meadD2 = mdx * mdx + mdz * mdz;
  if (meadD2 < 240) {
    const blend = 240 - meadD2;
    h = truncDiv(h * (240 - blend) + 21 * blend, 240);
  }

  const rdx = x - 284, rdz = z - 252;
  const ridgeD2 = rdx * rdx + truncDiv(rdz * rdz * 3, 4);
  if (ridgeD2 < 520) h += truncDiv((520 - ridgeD2) * 17, 520);

  const pdx = x - 278, pdz = z - 318;
  const peakD2 = truncDiv(pdx * pdx, 3) + pdz * pdz;
  if (peakD2 < 1100) h += truncDiv((1100 - peakD2) * 24, 1100);

  const p2dx = x - 216, p2dz = z - 306;
  const p2D2 = p2dx * p2dx + p2dz * p2dz;
  if (p2D2 < 680) h += truncDiv((680 - p2D2) * 21, 680);

  const cdx = x - 222, cdz = z - 220;
  const camD2 = cdx * cdx + cdz * cdz;
  if (camD2 < 260) {
    const cap = 22 + truncDiv(camD2, 36);
    if (h > cap) h = cap;
  }
  return h < 4 ? 4 : (h > 52 ? 52 : h);
}

class JsChunk {
  constructor(cx, cz) {
    this.cx = cx;
    this.cz = cz;
    this.blocks = new Uint8Array(CHUNK_VOL);
    this.light = new Uint8Array(CHUNK_VOL);
    this.nextLight = new Uint8Array(CHUNK_VOL);
    this.meshQuads = new BigUint64Array(4096);
    this.quadCount = 0;
    this.meshHash = FNV_OFFSET;
  }
}

class JsMob {
  constructor(px, py, pz, vx, vy, vz, flags, i) {
    this.px = Math.fround(px);
    this.py = Math.fround(py);
    this.pz = Math.fround(pz);
    this.vx = Math.fround(vx);
    this.vy = Math.fround(vy);
    this.vz = Math.fround(vz);
    this.hp = Math.fround(20.0);
    this.flags = flags >>> 0;
    const i64 = BigInt(i);
    this.cold0 = (i64 * 3n + 1000n) & MASK64;
    this.cold15 = (i64 * 18n + 1015n) & MASK64;
  }
  tick(id, heightmap, blasts, frame) {
    const dt = Math.fround(0.03125);
    let px = this.px, py = this.py, pz = this.pz;
    let vx = this.vx, vy = this.vy, vz = this.vz, hp = this.hp;
    for (let bi = 0; bi < blasts.length; ++bi) {
      const b = blasts[bi];
      const dx = Math.fround(px - Math.fround(b.cx + 0.5));
      const dy = Math.fround(py - Math.fround(b.cy + 0.5));
      const dz = Math.fround(pz - Math.fround(b.cz + 0.5));
      const d2 = Math.fround(Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy)) + Math.fround(dz * dz));
      if (d2 < 324.0 && d2 > 0.0625) {
        const d = Math.fround(Math.sqrt(d2));
        const invD = Math.fround(1.0 / d);
        const push = Math.fround(Math.fround(18.0 - d) * Math.fround(0.65));
        vx = Math.fround(vx + Math.fround(Math.fround(dx * invD) * push));
        vy = Math.fround(vy + Math.fround(Math.fround(4.5) + Math.fround(push * Math.fround(0.5))));
        vz = Math.fround(vz + Math.fround(Math.fround(dz * invD) * push));
        const nhp = Math.fround(hp - Math.fround(push * Math.fround(0.4)));
        hp = nhp > 1.0 ? nhp : Math.fround(1.0);
      }
    }
    const steerH = mix32((id ^ Math.imul(frame, 0x9e3779b9) ^ this.flags) >>> 0);
    const ax = Math.fround(Math.fround((steerH & 255) - 127.5) * Math.fround(0.025));
    const az = Math.fround(Math.fround(((steerH >>> 8) & 255) - 127.5) * Math.fround(0.025));
    const damp = Math.fround(0.96875);
    const grav = Math.fround(18.0 * dt);
    const half = Math.fround(0.5);
    const qtr = Math.fround(0.25);

    for (let sub = 0; sub < 4; ++sub) {
      vx = Math.fround(Math.fround(vx + Math.fround(ax * dt)) * damp);
      vz = Math.fround(Math.fround(vz + Math.fround(az * dt)) * damp);
      vy = Math.fround(vy - grav);
      px = Math.fround(px + Math.fround(vx * dt));
      pz = Math.fround(pz + Math.fround(vz * dt));
      py = Math.fround(py + Math.fround(vy * dt));

      if (px < 4.0) { px = 4.0; vx = Math.fround(-vx * half); }
      else if (px > 507.0) { px = 507.0; vx = Math.fround(-vx * half); }
      if (pz < 4.0) { pz = 4.0; vz = Math.fround(-vz * half); }
      else if (pz > 507.0) { pz = 507.0; vz = Math.fround(-vz * half); }

      let ix = px | 0; if (ix < 0) ix = 0; else if (ix >= WX) ix = WX - 1;
      let iz = pz | 0; if (iz < 0) iz = 0; else if (iz >= WZ) iz = WZ - 1;
      const gy = Math.fround(heightmap[iz * WX + ix] + 1);
      if (py < gy) {
        py = gy;
        vy = vy < -0.5 ? Math.fround(-vy * qtr) : 0;
        if (((steerH >>> 16) & 63) === 0) vy = 4.5;
      }
      if (py > 61.0) { py = 61.0; vy = 0; }
    }
    this.px = px; this.py = py; this.pz = pz;
    this.vx = vx; this.vy = vy; this.vz = vz; this.hp = hp;
  }
}

console.log("=== PHASECRAFT BEFORE REFERENCE (Node.js V8 OOP Single-Threaded) ===");
const tGen0 = performance.now();
const chunkMap = new Map();
for (let cz = 0; cz < CZ; ++cz)
  for (let cx = 0; cx < CX; ++cx)
    chunkMap.set((cz << 5) | cx, new JsChunk(cx, cz));

const heightmap = new Uint8Array(WX * WZ);
function getChunk(cx, cz) {
  if (cx < 0 || cx >= CX || cz < 0 || cz >= CZ) return null;
  return chunkMap.get((cz << 5) | cx);
}
function getBlock(wx, y, wz) {
  if (wx < 0 || wx >= WX || y < 0 || y >= WY || wz < 0 || wz >= WZ) return BLK_AIR;
  return chunkMap.get(((wz >> 4) << 5) | (wx >> 4)).blocks[(y << 8) | ((wz & 15) << 4) | (wx & 15)];
}
function getLight(wx, y, wz) {
  if (wx < 0 || wx >= WX || y < 0 || y >= WY || wz < 0 || wz >= WZ) return 0xf0;
  return chunkMap.get(((wz >> 4) << 5) | (wx >> 4)).light[(y << 8) | ((wz & 15) << 4) | (wx & 15)];
}
function setBlock(wx, y, wz, id) {
  if (wx < 0 || wx >= WX || y < 0 || y >= WY || wz < 0 || wz >= WZ) return;
  chunkMap.get(((wz >> 4) << 5) | (wx >> 4)).blocks[(y << 8) | ((wz & 15) << 4) | (wx & 15)] = id;
}
function recomputeHmap(cx, cz) {
  const c = getChunk(cx, cz);
  const bx0 = cx * CW, bz0 = cz * CD;
  for (let lz = 0; lz < CD; ++lz) {
    const wz = bz0 + lz;
    for (let lx = 0; lx < CW; ++lx) {
      let top = 0;
      for (let y = CH - 1; y >= 0; --y) {
        if (isWalkable(c.blocks[(y << 8) | (lz << 4) | lx])) { top = y; break; }
      }
      heightmap[wz * WX + bx0 + lx] = top;
    }
  }
}

// Generate world (identical integer formula!)
for (let cz = 0; cz < CZ; ++cz) {
  for (let cx = 0; cx < CX; ++cx) {
    const c = getChunk(cx, cz);
    for (let lz = 0; lz < CD; ++lz) {
      const wz = cz * CD + lz;
      for (let lx = 0; lx < CW; ++lx) {
        const wx = cx * CW + lx;
        const h = terrainHeight(wx, wz);
        const rn = valueNoise2d(wx, wz, 3, 707);
        const snowTh = 37 + (rn >> 8);
        const stoneTh = 29 + (rn >> 7);
        const hSub3 = h > 3 ? h - 3 : 0;
        for (let y = 0; y < CH; ++y) {
          let blk;
          if (y <= 1) blk = BLK_BEDROCK;
          else if (y < hSub3) blk = BLK_STONE;
          else if (y < h) blk = h <= SEA_LEVEL + 1 ? BLK_SAND : (h >= snowTh ? BLK_STONE : BLK_DIRT);
          else if (y === h) {
            if (h <= SEA_LEVEL + 1) blk = BLK_SAND;
            else if (h >= snowTh) blk = BLK_SNOW;
            else if (h >= stoneTh) blk = BLK_STONE;
            else blk = BLK_GRASS;
          } else if (y <= SEA_LEVEL) blk = BLK_WATER;
          else blk = BLK_AIR;
          c.blocks[(y << 8) | (lz << 4) | lx] = blk;
        }
      }
    }
  }
}
for (let z = 240; z <= 262; ++z) {
  for (let x = 264; x <= 292; ++x) {
    const h = terrainHeight(x, z);
    const bdx = x - 269, bdz = z - 247, bd2 = bdx * bdx + bdz * bdz;
    if (bd2 <= 18) {
      setBlock(x, 19, z, BLK_SCORCHED);
      setBlock(x, 20, z, bd2 <= 12 ? BLK_LAVA : BLK_SCORCHED);
      for (let ay = 21; ay <= Math.min(h + 5, 60); ++ay) setBlock(x, ay, z, BLK_AIR);
    }
    const pathZ = 247 + truncDiv((x - 268) * 6, 18);
    const distCh = Math.abs(z - pathZ);
    if (x >= 268 && x <= 288 && distCh <= 2) {
      const ly = Math.max(h - 1, 20);
      const hDown = terrainHeight(x - 1, z);
      const lowY = x <= 272 ? 20 : Math.min(Math.max(hDown - 1, 20), ly);
      if (distCh <= 1) {
        for (let vy = lowY; vy <= ly; ++vy) setBlock(x, vy, z, BLK_LAVA);
        setBlock(x, lowY - 1, z, BLK_SCORCHED);
        for (let ay = ly + 1; ay <= Math.min(h + 4, 60); ++ay) setBlock(x, ay, z, BLK_AIR);
      } else if (bd2 > 18) {
        for (let vy = lowY; vy <= ly; ++vy) setBlock(x, vy, z, BLK_SCORCHED);
        setBlock(x, ly + 1, z, BLK_STONE);
      }
    }
  }
}
for (let cz = 2; cz < CZ - 2; ++cz) {
  for (let cx = 2; cx < CX - 2; ++cx) {
    if (cx >= 14 && cx <= 18 && cz >= 14 && cz <= 18) continue;
    const h = mix32(((cz << 8) ^ cx ^ 0x55aa1234) >>> 0);
    if ((h & 7) === 0) {
      const gx = cx * CW + 4 + ((h >>> 4) & 7);
      const gz = cz * CD + 4 + ((h >>> 8) & 7);
      const gy = terrainHeight(gx, gz);
      if (gy > SEA_LEVEL + 2) {
        for (let dz = -1; dz <= 1; ++dz)
          for (let dx = -1; dx <= 1; ++dx) {
            setBlock(gx + dx, gy, gz + dz, BLK_LAVA);
            setBlock(gx + dx, gy + 1, gz + dz, BLK_AIR);
          }
      }
    }
  }
}
for (let gz = 10; gz < WZ - 10; gz += 6) {
  for (let gx = 10; gx < WX - 10; gx += 6) {
    const h = mix32((Math.imul(gx, 73856093) ^ Math.imul(gz, 19349663)) >>> 0);
    if ((h & 3) !== 0) continue;
    const wx = gx + ((h >>> 4) & 3), wz = gz + ((h >>> 8) & 3);
    if (wx >= 214 && wx <= 242 && wz >= 214 && wz <= 242) continue;
    if (wx >= 238 && wx <= 264 && wz >= 232 && wz <= 248) continue;
    if (wx >= 264 && wx <= 290 && wz >= 238 && wz <= 262) continue;
    if (wx >= 264 && wx <= 276 && wz >= 262 && wz <= 274) continue;
    if (wx >= 222 && wx <= 265 && wz >= 260 && wz <= 266) continue;
    const sy = terrainHeight(wx, wz);
    if (sy <= SEA_LEVEL + 1 || sy >= 35) continue;
    if (getBlock(wx, sy, wz) !== BLK_GRASS) continue;
    const trunkH = 4 + ((h >>> 12) % 3);
    for (let ty = 1; ty <= trunkH; ++ty) setBlock(wx, sy + ty, wz, BLK_OAK_LOG);
    const top = sy + trunkH;
    for (let dy = -1; dy <= 2; ++dy) {
      const r = dy <= 0 ? 2 : 1;
      for (let dz = -r; dz <= r; ++dz)
        for (let dx = -r; dx <= r; ++dx) {
          if (dy === 2 && Math.abs(dx) === 1 && Math.abs(dz) === 1) continue;
          if (dy <= 0 && Math.abs(dx) === 2 && Math.abs(dz) === 2 && ((dx + dz + dy) & 1) === 0) continue;
          if (getBlock(wx + dx, top + dy, wz + dz) === BLK_AIR) setBlock(wx + dx, top + dy, wz + dz, BLK_LEAVES);
        }
    }
  }
}
for (let x = 224; x <= 263; ++x) {
  for (let z = 262; z <= 264; ++z) {
    setBlock(x, SEA_LEVEL + 1, z, BLK_OAK_LOG);
    setBlock(x, SEA_LEVEL + 2, z, BLK_AIR);
    setBlock(x, SEA_LEVEL + 3, z, BLK_AIR);
  }
  if (x === 226 || x === 234 || x === 242 || x === 250 || x === 258) {
    for (const pz of [262, 264]) {
      const bed = terrainHeight(x, pz);
      for (let py = bed; py <= SEA_LEVEL; ++py) setBlock(x, py, pz, BLK_OAK_LOG);
    }
    setBlock(x, SEA_LEVEL + 2, 262, BLK_STONE); setBlock(x, SEA_LEVEL + 3, 262, BLK_TORCH);
    setBlock(x, SEA_LEVEL + 2, 264, BLK_STONE); setBlock(x, SEA_LEVEL + 3, 264, BLK_TORCH);
  }
}
const twX = 270, twZ = 268, twY = terrainHeight(twX, twZ);
for (let dz = -2; dz <= 2; ++dz)
  for (let dx = -2; dx <= 2; ++dx) {
    const gh = terrainHeight(twX + dx, twZ + dz);
    for (let fy = gh; fy < twY; ++fy) setBlock(twX + dx, fy, twZ + dz, BLK_STONE);
  }
for (let dy = 0; dy <= 9; ++dy)
  for (let dz = -2; dz <= 2; ++dz)
    for (let dx = -2; dx <= 2; ++dx) {
      const edge = Math.abs(dx) === 2 || Math.abs(dz) === 2;
      const corner = Math.abs(dx) === 2 && Math.abs(dz) === 2;
      if (dy === 0) setBlock(twX + dx, twY + dy, twZ + dz, BLK_STONE);
      else if (corner && dy <= 8) setBlock(twX + dx, twY + dy, twZ + dz, BLK_OAK_LOG);
      else if (edge && (dy < 9 || ((dx + dz) & 1) === 0)) {
        const win = (dy === 4 || dy === 5) && (dx === 0 || dz === 0);
        setBlock(twX + dx, twY + dy, twZ + dz, win ? BLK_AIR : BLK_STONE);
      } else if (dy === 8) setBlock(twX + dx, twY + dy, twZ + dz, BLK_OAK_LOG);
      else setBlock(twX + dx, twY + dy, twZ + dz, BLK_AIR);
    }
for (const [dx, dz] of [[-2,-2],[2,-2],[-2,2],[2,2]]) setBlock(twX + dx, twY + 10, twZ + dz, BLK_TORCH);
setBlock(twX, twY + 4, twZ, BLK_TORCH);

for (const [px, pz] of [[234,232],[240,234],[246,235],[254,235],[261,238],[262,248],[260,260],[254,268],[234,248],[230,256],[244,254],[256,256],[266,264],[229,236]]) {
  const py = terrainHeight(px, pz);
  if (py > SEA_LEVEL) { setBlock(px, py + 1, pz, BLK_OAK_LOG); setBlock(px, py + 2, pz, BLK_TORCH); }
}
for (const [bx, bz] of [[229,230],[230,230],[229,231]]) setBlock(bx, terrainHeight(bx, bz) + 1, bz, BLK_STONE);

for (const [tx, tz] of [[254,239],[255,239],[254,240],[256,240],[253,241],[245,238],[246,238],[245,239],[260,239],[261,239],[260,240],[247,243],[248,243],[258,244],[259,244],[240,236],[241,236]]) {
  const ty = terrainHeight(tx, tz);
  setBlock(tx, ty + 1, tz, BLK_TNT);
  if ((tx === 245 && tz === 238) || (tx === 260 && tz === 239) || (tx === 258 && tz === 244) || (tx === 240 && tz === 236))
    setBlock(tx, ty + 2, tz, BLK_TNT);
}
for (let wave = 0; wave < 16; ++wave) {
  const wx = 128 + ((wave * 37) % 256), wz = 128 + ((wave * 53 + 29) % 256);
  const wy = terrainHeight(wx, wz);
  if (wy > SEA_LEVEL + 1)
    for (let dz = -1; dz <= 1; ++dz)
      for (let dx = -1; dx <= 1; ++dx) setBlock(wx + dx, wy + 1, wz + dz, BLK_TNT);
}
for (let cz = 0; cz < CZ; ++cz) for (let cx = 0; cx < CX; ++cx) recomputeHmap(cx, cz);

const mobs = new Array(N_MOBS);
for (let i = 0; i < N_MOBS; ++i) {
  const h0 = mix32((i + 17) >>> 0);
  const h1 = mix32((i + 100017) >>> 0);
  const h2 = mix32((i + 200017) >>> 0);
  let mx, mz;
  if (i < 1024) {
    mx = Math.fround(228.0 + Math.fround(Math.fround((h0 & 65535) / 65536.0) * 52.0));
    mz = Math.fround(230.0 + Math.fround(Math.fround(((h0 >>> 16) & 65535) / 65536.0) * 52.0));
  } else {
    mx = Math.fround(8.0 + Math.fround(Math.fround((h0 & 65535) / 65536.0) * 496.0));
    mz = Math.fround(8.0 + Math.fround(Math.fround(((h0 >>> 16) & 65535) / 65536.0) * 496.0));
  }
  let ix = Math.max(0, Math.min(WX - 1, mx | 0));
  let iz = Math.max(0, Math.min(WZ - 1, mz | 0));
  let gy = heightmap[iz * WX + ix];
  if (i < 1024 && gy <= SEA_LEVEL) {
    mx = Math.fround(248.0 + Math.fround(Math.fround((h1 & 255) / 255.0) * 20.0));
    mz = Math.fround(232.0 + Math.fround(Math.fround(((h1 >>> 8) & 255) / 255.0) * 18.0));
    ix = Math.max(0, Math.min(WX - 1, mx | 0));
    iz = Math.max(0, Math.min(WZ - 1, mz | 0));
    gy = heightmap[iz * WX + ix];
  }
  const vx = Math.fround(Math.fround((h1 & 1023) - 512.0) * Math.fround(0.008));
  const vz = Math.fround(Math.fround(((h1 >>> 10) & 1023) - 512.0) * Math.fround(0.008));
  mobs[i] = new JsMob(mx, gy + 1, mz, vx, 0, vz, h2, i);
}

function relightChunksJs(dirtyCids) {
  for (let di = 0; di < dirtyCids.length; ++di) {
    const cid = dirtyCids[di];
    const cx = cid & 31, cz = cid >> 5;
    const c = chunkMap.get(cid);
    const cblk = c.blocks;
    const sky = new Uint8Array(CHUNK_VOL);
    const blk = new Uint8Array(CHUNK_VOL);
    const skyQ = new Uint16Array(CHUNK_VOL);
    const blkQ = new Uint16Array(CHUNK_VOL);
    let sh = 0, st = 0, bh = 0, bt = 0;
    let maxY = 0;

    for (let lz = 0; lz < CD; ++lz) {
      for (let lx = 0; lx < CW; ++lx) {
        let sVal = 15, topY = 0;
        for (let y = CH - 1; y >= 0; --y) {
          const li = (y << 8) | (lz << 4) | lx;
          const b = cblk[li];
          if (b !== BLK_AIR && topY === 0) { topY = y; if (y > maxY) maxY = y; }
          const att = lightAtten(b);
          if (att >= 16) sVal = 0;
          else {
            if (att > 1) sVal = sVal > att - 1 ? sVal - (att - 1) : 0;
            sky[li] = sVal;
          }
          const em = blockEmissive(b);
          if (em > 0) { blk[li] = em; blkQ[bt++] = li; }
        }
      }
    }
    const yLim = Math.min(maxY + 1, CH - 1);
    for (let y = 0; y <= yLim; ++y) {
      const yo = y << 8;
      for (let lz = 0; lz < CD; ++lz) {
        const zo = yo | (lz << 4);
        for (let lx = 0; lx < CW; ++lx) {
          const li = zo | lx;
          const lv = sky[li];
          if (lv <= 1) continue;
          if ((lx > 0 && sky[li - 1] + 1 < lv) || (lx < 15 && sky[li + 1] + 1 < lv) ||
              (lz > 0 && sky[li - 16] + 1 < lv) || (lz < 15 && sky[li + 16] + 1 < lv) ||
              (y > 0 && sky[li - 256] + 1 < lv) || (y + 1 < CH && sky[li + 256] + 1 < lv)) {
            skyQ[st++] = li;
          }
        }
      }
    }
    const seedB = (nc, nlx, nlz, lx, lz, y) => {
      const li = (y << 8) | (lz << 4) | lx;
      const att = lightAtten(cblk[li]);
      if (att >= 16) return;
      const nl = nc.light[(y << 8) | (nlz << 4) | nlx];
      const ns = (nl >> 4) > att ? (nl >> 4) - att : 0;
      const nb = (nl & 15) > att ? (nl & 15) - att : 0;
      if (ns > sky[li]) { sky[li] = ns; skyQ[st++ & (CHUNK_VOL - 1)] = li; }
      if (nb > blk[li]) { blk[li] = nb; blkQ[bt++ & (CHUNK_VOL - 1)] = li; }
    };
    const nl = getChunk(cx - 1, cz); if (nl) for (let y = 0; y < CH; ++y) for (let lz = 0; lz < CD; ++lz) seedB(nl, 15, lz, 0, lz, y);
    const nr = getChunk(cx + 1, cz); if (nr) for (let y = 0; y < CH; ++y) for (let lz = 0; lz < CD; ++lz) seedB(nr, 0, lz, 15, lz, y);
    const nb = getChunk(cx, cz - 1); if (nb) for (let y = 0; y < CH; ++y) for (let lx = 0; lx < CW; ++lx) seedB(nb, lx, 15, lx, 0, y);
    const nf = getChunk(cx, cz + 1); if (nf) for (let y = 0; y < CH; ++y) for (let lx = 0; lx < CW; ++lx) seedB(nf, lx, 0, lx, 15, y);

    while (sh !== st) {
      const cur = skyQ[sh++ & (CHUNK_VOL - 1)];
      const lv = sky[cur];
      if (lv <= 1) continue;
      const lx = cur & 15, lz = (cur >> 4) & 15, y = cur >> 8;
      if (lx > 0) { const ni = cur - 1, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > sky[ni]) { sky[ni] = lv - a; skyQ[st++ & (CHUNK_VOL - 1)] = ni; } }
      if (lx < 15) { const ni = cur + 1, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > sky[ni]) { sky[ni] = lv - a; skyQ[st++ & (CHUNK_VOL - 1)] = ni; } }
      if (lz > 0) { const ni = cur - 16, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > sky[ni]) { sky[ni] = lv - a; skyQ[st++ & (CHUNK_VOL - 1)] = ni; } }
      if (lz < 15) { const ni = cur + 16, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > sky[ni]) { sky[ni] = lv - a; skyQ[st++ & (CHUNK_VOL - 1)] = ni; } }
      if (y > 0) { const ni = cur - 256, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > sky[ni]) { sky[ni] = lv - a; skyQ[st++ & (CHUNK_VOL - 1)] = ni; } }
      if (y + 1 < CH) { const ni = cur + 256, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > sky[ni]) { sky[ni] = lv - a; skyQ[st++ & (CHUNK_VOL - 1)] = ni; } }
    }
    while (bh !== bt) {
      const cur = blkQ[bh++ & (CHUNK_VOL - 1)];
      const lv = blk[cur];
      if (lv <= 1) continue;
      const lx = cur & 15, lz = (cur >> 4) & 15, y = cur >> 8;
      if (lx > 0) { const ni = cur - 1, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > blk[ni]) { blk[ni] = lv - a; blkQ[bt++ & (CHUNK_VOL - 1)] = ni; } }
      if (lx < 15) { const ni = cur + 1, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > blk[ni]) { blk[ni] = lv - a; blkQ[bt++ & (CHUNK_VOL - 1)] = ni; } }
      if (lz > 0) { const ni = cur - 16, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > blk[ni]) { blk[ni] = lv - a; blkQ[bt++ & (CHUNK_VOL - 1)] = ni; } }
      if (lz < 15) { const ni = cur + 16, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > blk[ni]) { blk[ni] = lv - a; blkQ[bt++ & (CHUNK_VOL - 1)] = ni; } }
      if (y > 0) { const ni = cur - 256, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > blk[ni]) { blk[ni] = lv - a; blkQ[bt++ & (CHUNK_VOL - 1)] = ni; } }
      if (y + 1 < CH) { const ni = cur + 256, a = lightAtten(cblk[ni]); if (a < 16 && lv > a && lv - a > blk[ni]) { blk[ni] = lv - a; blkQ[bt++ & (CHUNK_VOL - 1)] = ni; } }
    }
    const nlOut = c.nextLight;
    for (let i = 0; i < CHUNK_VOL; ++i) nlOut[i] = (sky[i] << 4) | (blk[i] & 0x0f);
  }
  for (let di = 0; di < dirtyCids.length; ++di) {
    const c = chunkMap.get(dirtyCids[di]);
    c.light.set(c.nextLight);
  }
}

function remeshChunksJs(dirtyCids) {
  const maskY = new Uint16Array(256);
  const maskS = new Uint16Array(16 * 64);
  for (let di = 0; di < dirtyCids.length; ++di) {
    const cid = dirtyCids[di];
    const cx = cid & 31, cz = cid >> 5;
    const bx0 = cx * CW, bz0 = cz * CD;
    const c = chunkMap.get(cid);
    const cblk = c.blocks, clgt = c.light;
    let qc = 0, hash = FNV_OFFSET;

    for (let face = 0; face < 2; ++face) {
      for (let y = 0; y < CH; ++y) {
        const rb = y << 8; let any = false;
        for (let i2 = 0; i2 < 256; ++i2) {
          const b = cblk[rb | i2]; let key = 0;
          if (b !== BLK_AIR) {
            let nb = BLK_AIR, nl = 0xf0;
            if (face === 0) { if (y + 1 < CH) { const ni = ((y + 1) << 8) | i2; nb = cblk[ni]; nl = clgt[ni]; } }
            else if (y > 0) { const ni = ((y - 1) << 8) | i2; nb = cblk[ni]; nl = clgt[ni]; }
            if (b === BLK_WATER ? nb === BLK_AIR : !isOpaque(nb)) { key = (b << 8) | nl; any = true; }
          }
          maskY[i2] = key;
        }
        if (!any) continue;
        for (let v = 0; v < 16; ++v) {
          for (let u = 0; u < 16; ) {
            const k = maskY[(v << 4) | u]; if (k === 0) { ++u; continue; }
            let w = 1; while (u + w < 16 && maskY[(v << 4) | (u + w)] === k) ++w;
            let h = 1;
            growH: while (v + h < 16) {
              for (let du = 0; du < w; ++du) if (maskY[((v + h) << 4) | (u + du)] !== k) break growH;
              ++h;
            }
            for (let dv = 0; dv < h; ++dv) for (let du = 0; du < w; ++du) maskY[((v + dv) << 4) | (u + du)] = 0;
            const desc = (BigInt(face) << 48n) | (BigInt(k) << 32n) | (BigInt(y) << 24n) |
                         (BigInt(u) << 18n) | (BigInt(v) << 12n) | (BigInt(w) << 6n) | BigInt(h);
            if (qc < c.meshQuads.length) c.meshQuads[qc] = desc;
            hash = fnv1a_u64(hash, desc);
            qc++; u += w;
          }
        }
      }
    }
    for (let face = 2; face < 6; ++face) {
      for (let slice = 0; slice < 16; ++slice) {
        const isBorder = (face === 2 && slice === 15) || (face === 3 && slice === 0) || (face === 4 && slice === 15) || (face === 5 && slice === 0);
        let any = false;
        for (let y = 0; y < CH; ++y) {
          const yo = y << 8;
          for (let u = 0; u < 16; ++u) {
            const lx = face <= 3 ? slice : u, lz = face <= 3 ? u : slice;
            const li = yo | (lz << 4) | lx;
            const b = cblk[li]; let key = 0;
            if (b !== BLK_AIR) {
              let nb, nl;
              if (!isBorder) {
                const ni = face === 2 ? li + 1 : (face === 3 ? li - 1 : (face === 4 ? li + 16 : li - 16));
                nb = cblk[ni]; nl = clgt[ni];
              } else {
                const dx = face === 2 ? 1 : (face === 3 ? -1 : 0);
                const dz = face === 4 ? 1 : (face === 5 ? -1 : 0);
                nb = getBlock(bx0 + lx + dx, y, bz0 + lz + dz);
                nl = getLight(bx0 + lx + dx, y, bz0 + lz + dz);
              }
              if (b === BLK_WATER ? nb === BLK_AIR : !isOpaque(nb)) { key = (b << 8) | nl; any = true; }
            }
            maskS[(y << 4) | u] = key;
          }
        }
        if (!any) continue;
        for (let y = 0; y < CH; ++y) {
          for (let u = 0; u < 16; ) {
            const k = maskS[(y << 4) | u]; if (k === 0) { ++u; continue; }
            let w = 1; while (u + w < 16 && maskS[(y << 4) | (u + w)] === k) ++w;
            let h = 1;
            growY: while (y + h < CH) {
              for (let du = 0; du < w; ++du) if (maskS[((y + h) << 4) | (u + du)] !== k) break growY;
              ++h;
            }
            for (let dy = 0; dy < h; ++dy) for (let du = 0; du < w; ++du) maskS[((y + dy) << 4) | (u + du)] = 0;
            const desc = (BigInt(face) << 48n) | (BigInt(k) << 32n) | (BigInt(slice) << 24n) |
                         (BigInt(u) << 18n) | (BigInt(y) << 12n) | (BigInt(w) << 6n) | BigInt(h);
            if (qc < c.meshQuads.length) c.meshQuads[qc] = desc;
            hash = fnv1a_u64(hash, desc);
            qc++; u += w;
          }
        }
      }
    }
    c.quadCount = qc;
    c.meshHash = hash;
  }
}

function detonateJs(cx0, cy0, cz0, radius, dirtyFlags) {
  const queue = [{ cx: cx0, cy: cy0, cz: cz0, radius }];
  const exec = [];
  let qi = 0;
  while (qi < queue.length && exec.length < 12) {
    const ev = queue[qi++];
    const r = ev.radius, r2 = r * r, r2s = (r + 1) * (r + 1);
    for (let dy = -r; dy <= r; ++dy) {
      const y = ev.cy + dy; if (y <= 1 || y >= WY - 1) continue;
      for (let dz = -(r + 1); dz <= r + 1; ++dz) {
        const wz = ev.cz + dz; if (wz < 1 || wz >= WZ - 1) continue;
        for (let dx = -(r + 1); dx <= r + 1; ++dx) {
          const wx = ev.cx + dx; if (wx < 1 || wx >= WX - 1) continue;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > r2s) continue;
          const b = getBlock(wx, y, wz);
          if (b === BLK_BEDROCK) continue;
          if (b === BLK_TNT && d2 <= r2 && (dx || dy || dz) && queue.length < 12)
            queue.push({ cx: wx, cy: y, cz: wz, radius: Math.max(r - 1, 3) });
          if (d2 <= r2) {
            if (b !== BLK_AIR) {
              setBlock(wx, y, wz, (dy <= -r + 2 && (dx * dx + dz * dz) <= 3 && y <= 17) ? BLK_LAVA : BLK_AIR);
              dirtyFlags[((wz >> 4) << 5) | (wx >> 4)] = 1;
            }
          } else if (isOpaque(b) && b !== BLK_TNT && b !== BLK_LAVA) {
            setBlock(wx, y, wz, BLK_SCORCHED);
            dirtyFlags[((wz >> 4) << 5) | (wx >> 4)] = 1;
          }
        }
      }
    }
    exec.push(ev);
  }
  const orig = Uint8Array.from(dirtyFlags);
  for (let cid = 0; cid < N_CHUNKS; ++cid) {
    if (!orig[cid]) continue;
    const cx = cid & 31, cz = cid >> 5;
    recomputeHmap(cx, cz);
    for (let dz = -1; dz <= 1; ++dz)
      for (let dx = -1; dx <= 1; ++dx) {
        const nx = cx + dx, nz = cz + dz;
        if (nx >= 0 && nx < CX && nz >= 0 && nz < CZ) dirtyFlags[(nz << 5) | nx] = 1;
      }
  }
  return exec;
}

const allCids = Array.from({ length: N_CHUNKS }, (_, i) => i);
relightChunksJs(allCids);
relightChunksJs(allCids);
remeshChunksJs(allCids);
const initMs = performance.now() - tGen0;
console.log(`world_init_ms: ${initMs.toFixed(2)} | chunks: ${N_CHUNKS}`);

const frameMs = [], spikeMs = [], steadyMs = [];
const heroY = terrainHeight(254, 239);
for (let f = 0; f < TOTAL_FRAMES; ++f) {
  const t0 = performance.now();
  const dirtyFlags = new Uint8Array(N_CHUNKS);
  const blasts = [];
  const ring = f % 16;
  for (let k = 0; k < 16; ++k) dirtyFlags[((12 + ((k * 5 + f) % 8)) << 5) | (12 + ((ring + k * 3) % 8))] = 1;
  const isBlast = (f % 4) === 0 && f >= 4;
  if (isBlast) {
    const wave = (f / 4) - 1;
    if (wave === 0) blasts.push(...detonateJs(254, heroY + 1, 239, 5, dirtyFlags));
    else {
      const w1 = (wave - 1) % 16, bx1 = 128 + ((w1 * 37) % 256), bz1 = 128 + ((w1 * 53 + 29) % 256);
      blasts.push(...detonateJs(bx1, terrainHeight(bx1, bz1) + 1, bz1, 5, dirtyFlags));
      const w2 = (wave + 7) % 16, bx2 = 128 + ((w2 * 37) % 256), bz2 = 128 + ((w2 * 53 + 29) % 256);
      blasts.push(...detonateJs(bx2, terrainHeight(bx2, bz2) + 1, bz2, 4, dirtyFlags));
    }
  }
  const dirtyCids = [];
  for (let cid = 0; cid < N_CHUNKS; ++cid) if (dirtyFlags[cid]) dirtyCids.push(cid);
  relightChunksJs(dirtyCids);
  if (isBlast) relightChunksJs(dirtyCids);
  remeshChunksJs(dirtyCids);
  for (let i = 0; i < N_MOBS; ++i) mobs[i].tick(i, heightmap, blasts, f);
  const dt = performance.now() - t0;
  if (f >= WARMUP_FRAMES) {
    frameMs.push(dt);
    if (isBlast) spikeMs.push(dt); else steadyMs.push(dt);
  }
}

let voxelHash = FNV_OFFSET, lightHash = FNV_OFFSET, meshHash = FNV_OFFSET, finalQuads = 0;
for (let cid = 0; cid < N_CHUNKS; ++cid) {
  const c = chunkMap.get(cid);
  const bv = new BigUint64Array(c.blocks.buffer, c.blocks.byteOffset, CHUNK_VOL / 8);
  const lv = new BigUint64Array(c.light.buffer, c.light.byteOffset, CHUNK_VOL / 8);
  for (let i = 0; i < bv.length; ++i) {
    voxelHash = fnv1a_u64(voxelHash, bv[i]);
    lightHash = fnv1a_u64(lightHash, lv[i]);
  }
  meshHash = fnv1a_u64(meshHash, c.meshHash ^ (BigInt(c.quadCount) << 32n));
  finalQuads += c.quadCount;
}
let mobHotHash = FNV_OFFSET, mobColdHash = FNV_OFFSET;
for (let i = 0; i < N_MOBS; ++i) {
  const m = mobs[i];
  mobHotHash = fnv1a_u64(mobHotHash, BigInt(f32_bits(m.px)));
  mobHotHash = fnv1a_u64(mobHotHash, BigInt(f32_bits(m.py)));
  mobHotHash = fnv1a_u64(mobHotHash, BigInt(f32_bits(m.pz)));
  mobHotHash = fnv1a_u64(mobHotHash, BigInt(f32_bits(m.vx)));
  mobHotHash = fnv1a_u64(mobHotHash, BigInt(f32_bits(m.vy)));
  mobHotHash = fnv1a_u64(mobHotHash, BigInt(f32_bits(m.vz)));
  mobHotHash = fnv1a_u64(mobHotHash, BigInt(f32_bits(m.hp)));
  mobColdHash = fnv1a_u64(mobColdHash, m.cold0 ^ m.cold15);
}

frameMs.sort((a, b) => a - b);
spikeMs.sort((a, b) => a - b);
steadyMs.sort((a, b) => a - b);
const mean = frameMs.reduce((s, x) => s + x, 0) / frameMs.length;
const p50 = frameMs[frameMs.length >> 1];
const p95 = frameMs[Math.floor((frameMs.length * 95) / 100)];
const max = frameMs[frameMs.length - 1];
const sp95 = spikeMs[Math.floor((spikeMs.length * 95) / 100)];
const st50 = steadyMs[steadyMs.length >> 1];

console.log(`mean_ms: ${mean.toFixed(3)} | fps_mean: ${(1000 / mean).toFixed(1)}`);
console.log(`p50_ms:  ${p50.toFixed(3)} | fps_p50:  ${(1000 / p50).toFixed(1)}`);
console.log(`p95_ms:  ${p95.toFixed(3)} | max_ms:   ${max.toFixed(3)}`);
console.log(`steady_p50_ms: ${st50.toFixed(3)} | tnt_spike_p95_ms: ${sp95.toFixed(3)} | final_quads: ${finalQuads}`);
console.log(`voxel_hash:    0x${voxelHash.toString(16).padStart(16, "0")}`);
console.log(`light_hash:    0x${lightHash.toString(16).padStart(16, "0")}`);
console.log(`mesh_hash:     0x${meshHash.toString(16).padStart(16, "0")}`);
console.log(`mob_hot_hash:  0x${mobHotHash.toString(16).padStart(16, "0")}`);
console.log(`mob_cold_hash: 0x${mobColdHash.toString(16).padStart(16, "0")}`);
