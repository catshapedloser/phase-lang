const N = 2048;
const STEPS = 40;

function initBodies(px, py, pz, vx, vy, vz, mass) {
  let s = 123456789;
  const inv = 1.0 / 2147483648.0;
  for (let i = 0; i < N; i++) {
    s = (s * 1664525 + 1013904223) & 2147483647;
    px[i] = s * inv * 10.0 - 5.0;
    s = (s * 1664525 + 1013904223) & 2147483647;
    py[i] = s * inv * 10.0 - 5.0;
    s = (s * 1664525 + 1013904223) & 2147483647;
    pz[i] = s * inv * 10.0 - 5.0;
    s = (s * 1664525 + 1013904223) & 2147483647;
    vx[i] = s * inv * 0.2 - 0.1;
    s = (s * 1664525 + 1013904223) & 2147483647;
    vy[i] = s * inv * 0.2 - 0.1;
    s = (s * 1664525 + 1013904223) & 2147483647;
    vz[i] = s * inv * 0.2 - 0.1;
    s = (s * 1664525 + 1013904223) & 2147483647;
    mass[i] = 0.5 + s * inv * 1.5;
  }
}

function computeAccelerations(px, py, pz, mass, ax, ay, az) {
  for (let i = 0; i < N; i++) {
    const xi = px[i];
    const yi = py[i];
    const zi = pz[i];
    let fx = 0.0;
    let fy = 0.0;
    let fz = 0.0;
    for (let j = 0; j < N; j++) {
      const dx = px[j] - xi;
      const dy = py[j] - yi;
      const dz = pz[j] - zi;
      const r2 = dx * dx + dy * dy + dz * dz + 0.01;
      const invR = 1.0 / Math.sqrt(r2);
      const invR3 = invR * invR * invR;
      const f = mass[j] * invR3;
      fx += dx * f;
      fy += dy * f;
      fz += dz * f;
    }
    ax[i] = fx;
    ay[i] = fy;
    az[i] = fz;
  }
}

function integrateBodies(px, py, pz, vx, vy, vz, ax, ay, az) {
  for (let i = 0; i < N; i++) {
    const vxi = vx[i] + ax[i] * 0.005;
    const vyi = vy[i] + ay[i] * 0.005;
    const vzi = vz[i] + az[i] * 0.005;
    vx[i] = vxi;
    vy[i] = vyi;
    vz[i] = vzi;
    px[i] += vxi * 0.005;
    py[i] += vyi * 0.005;
    pz[i] += vzi * 0.005;
  }
}

function checksumBodies(px, py, pz) {
  let sum = 0n;
  for (let i = 0; i < N; i++) {
    const qx = BigInt(Math.floor(px[i] * 1000.0));
    const qy = BigInt(Math.floor(py[i] * 1000.0));
    const qz = BigInt(Math.floor(pz[i] * 1000.0));
    sum += qx + qy + qz;
  }
  return sum;
}

const px = new Float64Array(N);
const py = new Float64Array(N);
const pz = new Float64Array(N);
const vx = new Float64Array(N);
const vy = new Float64Array(N);
const vz = new Float64Array(N);
const ax = new Float64Array(N);
const ay = new Float64Array(N);
const az = new Float64Array(N);
const mass = new Float64Array(N);

initBodies(px, py, pz, vx, vy, vz, mass);

for (let step = 0; step < STEPS; step++) {
  computeAccelerations(px, py, pz, mass, ax, ay, az);
  integrateBodies(px, py, pz, vx, vy, vz, ax, ay, az);
}

console.log(checksumBodies(px, py, pz).toString());
