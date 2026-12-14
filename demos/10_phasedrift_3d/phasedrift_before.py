import math, time

def pacejka_lat(slip, fz, mu):
    b, c, e = 10.5, 1.65, -0.35
    ba = b * slip
    phi = ba - e * (ba - math.atan(ba))
    return mu * fz * math.sin(c * math.atan(phi))

n_cars, n_steps = 1000, 10
cars = [[32.0 + (c % 7), 4.5, 0.25, 0.42, 0.0] for c in range(n_cars)]
mu, camber, boost, dt = 1.05, 12.0 * 0.01745329, 1.58, 0.016
t0 = time.perf_counter()
for _ in range(n_steps):
    for c in cars:
        v_tot = math.sqrt(c[0] * c[0] + c[1] * c[1] + 0.1)
        sf = math.atan(c[1] / (abs(c[0]) + 1.0)) - 0.35
        sr = math.atan((c[1] - 1.35 * c[3]) / (abs(c[0]) + 1.0))
        fyf = pacejka_lat(sf, 6500.0, mu)
        fyr = pacejka_lat(sr, 6800.0, mu * 0.92)
        ax = 12.0 * boost - 0.002 * v_tot * v_tot
        ay = (fyf + fyr) / 1320.0 + 9.81 * math.sin(camber)
        c[0] += (ax + c[1] * c[3]) * dt
        c[1] += (ay - c[0] * c[3]) * dt
        c[3] += ((fyf * 1.3 - fyr * 1.35) / 2100.0) * dt
        c[2] += c[3] * dt
        c[4] += abs(sr) * v_tot * dt * 120.0
p_ms = (time.perf_counter() - t0) * 1000.0

rw, rh = 1280, 720
rgb = bytearray(rw * rh * 3)
tr0 = time.perf_counter()
for py in range(rh):
    for px in range(rw):
        fx = (px - 640.0) / 640.0
        idx = (py * rw + px) * 3
        if py < 300:
            t = py / 300.0
            rgb[idx] = min(255, int(28 + 190 * t))
            rgb[idx + 1] = min(255, int(16 + 75 * t))
            rgb[idx + 2] = min(255, int(64 + 70 * (1.0 - t)))
        else:
            depth = 1.0 / ((py - 299) / 420.0 + 0.04)
            curve = 0.35 * math.sin(depth * 0.22)
            dx_road = abs(fx - curve) * (1.0 + depth * 0.12)
            if dx_road < 0.62:
                base_c = 44 if int(depth * 1.4) % 2 == 0 else 36
                eg = 1 if dx_road > 0.56 else 0
                rgb[idx] = min(255, base_c + eg * 210)
                rgb[idx + 1] = min(255, base_c + eg * 80)
                rgb[idx + 2] = min(255, base_c + 12 + eg * 180)
            else:
                rgb[idx] = 18; rgb[idx + 1] = 24; rgb[idx + 2] = 36
r_ms = (time.perf_counter() - tr0) * 1000.0
print(f"[Python] physics_ms={p_ms:.3f} render_ms={r_ms:.3f} render_fps={1000.0 / (r_ms + 0.001):.2f}")
