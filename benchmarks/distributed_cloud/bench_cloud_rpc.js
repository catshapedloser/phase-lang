const MAGIC = 0x43525050;
const VER = 1;
const FNV_OFFSET = 14695981039346656037n;
const FNV_PRIME = 1099511628211n;
const MASK64 = 0xffffffffffffffffn;

function fnv1a64(buf, off, len) {
  let h = FNV_OFFSET;
  for (let i = 0; i < len; i++) {
    h ^= BigInt(buf[off + i]);
    h = (h * FNV_PRIME) & MASK64;
  }
  return h;
}

function hdrCrc32(buf) {
  let x = 0x811c9dc5;
  for (let i = 0; i < 20; i++) {
    x ^= buf[i];
    x = Math.imul(x, 0x01000193) >>> 0;
  }
  return x >>> 0;
}

function splitmix64(x) {
  x = (x + 0x9e3779b97f4a7c15n) & MASK64;
  x = ((x ^ (x >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  x = ((x ^ (x >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  return (x ^ (x >> 31n)) & MASK64;
}

const N = 500000;
const vnodes = [];
for (let s = 0; s < 64; s++) {
  for (let v = 0; v < 8; v++) {
    vnodes.push({ k: splitmix64((BigInt(s) << 32n) | BigInt(v)), s });
  }
}
vnodes.sort((a, b) => (a.k < b.k ? -1 : a.k > b.k ? 1 : 0));

const wire = new Uint8Array(64);
const dv = new DataView(wire.buffer);
const payload = new Uint8Array(32);
const q = new BigUint64Array(1024);
let head = 0, tail = 0;
let fold = 0n;

const t0 = performance.now();
for (let i = 0; i < N; i++) {
  for (let b = 0; b < 32; b++) payload[b] = (i + b * 17) & 0xff;
  const ph = fnv1a64(payload, 0, 32);
  dv.setUint32(0, MAGIC, true);
  dv.setUint16(4, VER, true);
  dv.setUint16(6, i & 0xffff, true);
  dv.setUint32(8, 1, true);
  dv.setUint32(12, i, true);
  dv.setUint32(16, 32, true);
  dv.setUint32(20, hdrCrc32(wire), true);
  dv.setBigUint64(24, ph, true);
  wire.set(payload, 32);

  const rm = dv.getUint32(0, true);
  const rplen = dv.getUint32(16, true);
  const rcrc = dv.getUint32(20, true);
  const rph = dv.getBigUint64(24, true);
  if (rm !== MAGIC || rcrc !== hdrCrc32(wire) || fnv1a64(wire, 32, rplen) !== rph) {
    throw new Error("verify failed");
  }
  let lo = 0, hi = vnodes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (vnodes[mid].k < rph) lo = mid + 1; else hi = mid;
  }
  if (lo === vnodes.length) lo = 0;
  q[head & 1023] = rph ^ BigInt(vnodes[lo].s);
  head++;
  fold ^= q[tail & 1023];
  tail++;
}
const ms = performance.now() - t0;
const label = typeof Bun !== "undefined" ? "TypeScript-Bun" : "NodeJS";
console.log(`lang=${label} ms=${ms.toFixed(3)} checksum=0x${fold.toString(16).padStart(16, "0")} frames=${N}`);
