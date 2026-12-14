function pacejkaLat(slip, fz, mu) {
  const b = 10.5, c = 1.65, e = -0.35;
  const ba = b * slip;
  const phi = ba - e * (ba - Math.atan(ba));
  return mu * fz * Math.sin(c * Math.atan(phi));
}
const nCars = 1000, nSteps = 10;
const cars = Array.from({ length: nCars }, (_, c) => ({
  vx: 32.0 + (c % 7), vy: 4.5, yaw: 0.25, r_yaw: 0.42, score: 0.0,
}));
const mu = 1.05, camber = 12.0 * 0.01745329, boost = 1.58, dt = 0.016;
const t0 = performance.now();
for (let st = 0; st < nSteps; st++) {
  for (let c = 0; c < nCars; c++) {
    const car = cars[c];
    const vTot = Math.sqrt(car.vx * car.vx + car.vy * car.vy + 0.1);
    const slipF = Math.atan(car.vy / (Math.abs(car.vx) + 1.0)) - 0.35;
    const slipR = Math.atan((car.vy - 1.35 * car.r_yaw) / (Math.abs(car.vx) + 1.0));
    const fyF = pacejkaLat(slipF, 6500.0, mu);
    const fyR = pacejkaLat(slipR, 6800.0, mu * 0.92);
    const ax = 12.0 * boost - 0.002 * vTot * vTot;
    const ay = (fyF + fyR) / 1320.0 + 9.81 * Math.sin(camber);
    car.vx += (ax + car.vy * car.r_yaw) * dt;
    car.vy += (ay - car.vx * car.r_yaw) * dt;
    car.r_yaw += ((fyF * 1.3 - fyR * 1.35) / 2100.0) * dt;
    car.yaw += car.r_yaw * dt;
    car.score += Math.abs(slipR) * vTot * dt * 120.0;
  }
}
const pMs = performance.now() - t0;
const rw = 1280, rh = 720;
const rgb = new Uint8Array(rw * rh * 3);
const tr0 = performance.now();
for (let py = 0; py < rh; py++) {
  for (let px = 0; px < rw; px++) {
    const fx = (px - 640.0) / 640.0;
    const idx = (py * rw + px) * 3;
    if (py < 300) {
      const t = py / 300.0;
      rgb[idx] = Math.min(255, 28 + 190 * t) | 0;
      rgb[idx + 1] = Math.min(255, 16 + 75 * t) | 0;
      rgb[idx + 2] = Math.min(255, 64 + 70 * (1 - t)) | 0;
    } else {
      const depth = 1.0 / ((py - 299) / 420.0 + 0.04);
      const curve = 0.35 * Math.sin(depth * 0.22);
      const dxRoad = Math.abs(fx - curve) * (1.0 + depth * 0.12);
      if (dxRoad < 0.62) {
        const baseC = ((depth * 1.4) | 0) % 2 === 0 ? 44 : 36;
        const eg = dxRoad > 0.56 ? 1 : 0;
        rgb[idx] = Math.min(255, baseC + eg * 210);
        rgb[idx + 1] = Math.min(255, baseC + eg * 80);
        rgb[idx + 2] = Math.min(255, baseC + 12 + eg * 180);
      } else {
        rgb[idx] = 18; rgb[idx + 1] = 24; rgb[idx + 2] = 36;
      }
    }
  }
}
const rMs = performance.now() - tr0;
console.log(`[Node.js] physics_ms=${pMs.toFixed(3)} render_ms=${rMs.toFixed(3)} render_fps=${(1000.0 / (rMs + 0.001)).toFixed(2)}`);
