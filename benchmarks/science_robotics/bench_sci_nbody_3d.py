import math

N = 2048
STEPS = 40


def init_bodies(px, py, pz, vx, vy, vz, mass):
    s = 123456789
    inv = 1.0 / 2147483648.0
    for i in range(N):
        s = (s * 1664525 + 1013904223) & 2147483647
        px[i] = s * inv * 10.0 - 5.0
        s = (s * 1664525 + 1013904223) & 2147483647
        py[i] = s * inv * 10.0 - 5.0
        s = (s * 1664525 + 1013904223) & 2147483647
        pz[i] = s * inv * 10.0 - 5.0
        s = (s * 1664525 + 1013904223) & 2147483647
        vx[i] = s * inv * 0.2 - 0.1
        s = (s * 1664525 + 1013904223) & 2147483647
        vy[i] = s * inv * 0.2 - 0.1
        s = (s * 1664525 + 1013904223) & 2147483647
        vz[i] = s * inv * 0.2 - 0.1
        s = (s * 1664525 + 1013904223) & 2147483647
        mass[i] = 0.5 + s * inv * 1.5


def compute_accelerations(px, py, pz, mass, ax, ay, az):
    sqrt = math.sqrt
    for i in range(N):
        xi = px[i]
        yi = py[i]
        zi = pz[i]
        fx = 0.0
        fy = 0.0
        fz = 0.0
        for j in range(N):
            dx = px[j] - xi
            dy = py[j] - yi
            dz = pz[j] - zi
            r2 = dx * dx + dy * dy + dz * dz + 0.01
            inv_r = 1.0 / sqrt(r2)
            inv_r3 = inv_r * inv_r * inv_r
            f = mass[j] * inv_r3
            fx += dx * f
            fy += dy * f
            fz += dz * f
        ax[i] = fx
        ay[i] = fy
        az[i] = fz


def integrate_bodies(px, py, pz, vx, vy, vz, ax, ay, az):
    for i in range(N):
        vxi = vx[i] + ax[i] * 0.005
        vyi = vy[i] + ay[i] * 0.005
        vzi = vz[i] + az[i] * 0.005
        vx[i] = vxi
        vy[i] = vyi
        vz[i] = vzi
        px[i] += vxi * 0.005
        py[i] += vyi * 0.005
        pz[i] += vzi * 0.005


def checksum_bodies(px, py, pz):
    floor = math.floor
    total = 0
    for i in range(N):
        qx = floor(px[i] * 1000.0)
        qy = floor(py[i] * 1000.0)
        qz = floor(pz[i] * 1000.0)
        total += qx + qy + qz
    return total


def main():
    px = [0.0] * N
    py = [0.0] * N
    pz = [0.0] * N
    vx = [0.0] * N
    vy = [0.0] * N
    vz = [0.0] * N
    ax = [0.0] * N
    ay = [0.0] * N
    az = [0.0] * N
    mass = [0.0] * N

    init_bodies(px, py, pz, vx, vy, vz, mass)

    for _ in range(STEPS):
        compute_accelerations(px, py, pz, mass, ax, ay, az)
        integrate_bodies(px, py, pz, vx, vy, vz, ax, ay, az)

    print(checksum_bodies(px, py, pz))


if __name__ == "__main__":
    main()
