W = 256
H = 256
N = W * H
STEPS = 80


def init_medium(c2):
    for y in range(H):
        row = y * W
        dy = y - 128
        dy2 = dy * dy
        if y < 88:
            base = 0.15
        elif y < 176:
            base = 0.19
        else:
            base = 0.13
        for x in range(W):
            dx = x - 128
            r2 = dx * dx + dy2
            c2[row + x] = 0.22 if r2 <= 676 else base


def fdtd_step(u_prev, u_curr, u_next, c2):
    for idx in range(N):
        y = idx >> 8
        x = idx & 255
        if 1 <= y < 255 and 1 <= x < 255:
            center = u_curr[idx]
            lap = u_curr[idx - 1] + u_curr[idx + 1] + u_curr[idx - 256] + u_curr[idx + 256] - 4.0 * center
            damp = 0.996 if (y < 8 or y >= 248 or x < 8 or x >= 248) else 1.0
            u_next[idx] = damp * (2.0 * center - u_prev[idx] + c2[idx] * lap)
        else:
            u_next[idx] = 0.0


def checksum_field(u):
    total = 0
    for idx in range(N):
        q = int(u[idx] * 1000000.0)
        w = (idx % 131) + 1
        total += q * w
    return total


def main():
    u0 = [0.0] * N
    u1 = [0.0] * N
    u2 = [0.0] * N
    c2 = [0.0] * N

    init_medium(c2)

    src1 = 100 * W + 100
    src2 = 100 * W + 156

    for t in range(STEPS):
        d = (float(t) - 12.0) * 0.22
        a = d * d
        amp = (1.0 - 2.0 * a) / (1.0 + a * a * 2.5)
        phase = t % 3
        if phase == 0:
            u1[src1] += amp
            u1[src2] += amp
            fdtd_step(u0, u1, u2, c2)
        elif phase == 1:
            u2[src1] += amp
            u2[src2] += amp
            fdtd_step(u1, u2, u0, c2)
        else:
            u0[src1] += amp
            u0[src2] += amp
            fdtd_step(u2, u0, u1, c2)

    last = (STEPS - 1) % 3
    final_u = u2 if last == 0 else (u0 if last == 1 else u1)
    print(checksum_field(final_u))


if __name__ == "__main__":
    main()
