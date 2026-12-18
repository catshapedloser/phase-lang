// Real-Time Robotics & Scientific Control Benchmark: Batched Discrete-Time LQR / Riccati Optimal Control (Node.js V8)
// 4,096 parallel 6-state, 2-control autonomous planar craft agents x 64 horizon steps (4 receding-horizon passes)

function main() {
    const n = 4096;
    const horizon = 64;
    const passes = 4;
    const dt = 0.05;

    const q0 = 4.0, q1 = 4.0, q2 = 2.5, q3 = 0.6, q4 = 0.6, q5 = 0.35;
    const r0 = 0.45, r1 = 0.30;

    const outCost = new Float64Array(n);
    const outTrace = new Float64Array(n);
    const outPx = new Float64Array(n);
    const outPy = new Float64Array(n);

    for (let k = 0; k < n; ++k) {
        const kf = k * 0.000244140625;
        const km1 = ((k * 17) & 63) * 0.015625;
        const km2 = ((k * 31 + 7) & 63) * 0.015625;

        const dv = 0.96 - 0.04 * kf;
        const dw = 0.92 - 0.05 * km1;
        const gx = 0.35 + 0.10 * kf;
        const gy = 0.08 * (km2 - 0.5);
        const kth = -0.06 - 0.03 * kf;

        const b30 = 0.04 + 0.015 * km1;
        const b31 = 0.012 * (kf - 0.5);
        const b40 = 0.18 + 0.04 * kf;
        const b41 = 0.015 * (km2 - 0.5);
        const b50 = 0.01 * (km1 - 0.5);
        const b51 = 0.22 + 0.05 * km2;

        let x0 = (kf - 0.5) * 2.4;
        let x1 = (km1 - 0.5) * 2.0;
        let x2 = (km2 - 0.5) * 0.4;
        let x3 = (km2 - 0.5) * 0.8;
        let x4 = (kf - 0.5) * 0.6;
        let x5 = (km1 - 0.5) * 0.3;

        let totalCost = 0.0;
        let finalTrace = 0.0;

        for (let pass = 0; pass < passes; ++pass) {
            const pf = pass * 0.25;
            const a32 = gx + 0.02 * pf;
            const a42 = gy - 0.01 * pf;
            const a52 = kth - 0.005 * pf;

            let p00 = q0 * 1.5, p01 = 0.0, p02 = 0.0, p03 = 0.0, p04 = 0.0, p05 = 0.0;
            let p11 = q1 * 1.5, p12 = 0.0, p13 = 0.0, p14 = 0.0, p15 = 0.0;
            let p22 = q2 * 1.5, p23 = 0.0, p24 = 0.0, p25 = 0.0;
            let p33 = q3 * 1.5, p34 = 0.0, p35 = 0.0;
            let p44 = q4 * 1.5, p45 = 0.0;
            let p55 = q5 * 1.5;

            let k00 = 0.0, k01 = 0.0, k02 = 0.0, k03 = 0.0, k04 = 0.0, k05 = 0.0;
            let k10 = 0.0, k11 = 0.0, k12 = 0.0, k13 = 0.0, k14 = 0.0, k15 = 0.0;

            for (let h = 0; h < horizon; ++h) {
                const m02 = p02 + a32 * p03 + a42 * p04 + a52 * p05;
                const m12 = p12 + a32 * p13 + a42 * p14 + a52 * p15;
                const m22 = p22 + a32 * p23 + a42 * p24 + a52 * p25;
                const m32 = p23 + a32 * p33 + a42 * p34 + a52 * p35;
                const m42 = p24 + a32 * p34 + a42 * p44 + a52 * p45;
                const m52 = p25 + a32 * p35 + a42 * p45 + a52 * p55;

                const m03 = dt * p00 + dv * p03;
                const m13 = dt * p01 + dv * p13;
                const m23 = dt * p02 + dv * p23;
                const m33 = dt * p03 + dv * p33;
                const m43 = dt * p04 + dv * p34;
                const m53 = dt * p05 + dv * p35;

                const m04 = dt * p01 + dv * p04;
                const m14 = dt * p11 + dv * p14;
                const m24 = dt * p12 + dv * p24;
                const m34 = dt * p13 + dv * p34;
                const m44 = dt * p14 + dv * p44;
                const m54 = dt * p15 + dv * p45;

                const m05 = dt * p02 + dw * p05;
                const m15 = dt * p12 + dw * p15;
                const m25 = dt * p22 + dw * p25;
                const m35 = dt * p23 + dw * p35;
                const m45 = dt * p24 + dw * p45;
                const m55 = dt * p25 + dw * p55;

                const apa00 = p00, apa01 = p01, apa02 = m02, apa03 = m03, apa04 = m04, apa05 = m05;
                const apa11 = p11, apa12 = m12, apa13 = m13, apa14 = m14, apa15 = m15;
                const apa22 = m22 + a32 * m32 + a42 * m42 + a52 * m52;
                const apa23 = m23 + a32 * m33 + a42 * m43 + a52 * m53;
                const apa24 = m24 + a32 * m34 + a42 * m44 + a52 * m54;
                const apa25 = m25 + a32 * m35 + a42 * m45 + a52 * m55;
                const apa33 = dt * m03 + dv * m33;
                const apa34 = dt * m04 + dv * m34;
                const apa35 = dt * m05 + dv * m35;
                const apa44 = dt * m14 + dv * m44;
                const apa45 = dt * m15 + dv * m45;
                const apa55 = dt * m25 + dw * m55;

                const g00 = b30 * p03 + b40 * p04 + b50 * p05;
                const g01 = b30 * p13 + b40 * p14 + b50 * p15;
                const g02 = b30 * m32 + b40 * m42 + b50 * m52;
                const g03 = b30 * m33 + b40 * m43 + b50 * m53;
                const g04 = b30 * m34 + b40 * m44 + b50 * m54;
                const g05 = b30 * m35 + b40 * m45 + b50 * m55;

                const g10 = b31 * p03 + b41 * p04 + b51 * p05;
                const g11 = b31 * p13 + b41 * p14 + b51 * p15;
                const g12 = b31 * m32 + b41 * m42 + b51 * m52;
                const g13 = b31 * m33 + b41 * m43 + b51 * m53;
                const g14 = b31 * m34 + b41 * m44 + b51 * m54;
                const g15 = b31 * m35 + b41 * m45 + b51 * m55;

                const pb30 = p33 * b30 + p34 * b40 + p35 * b50;
                const pb40 = p34 * b30 + p44 * b40 + p45 * b50;
                const pb50 = p35 * b30 + p45 * b40 + p55 * b50;

                const pb31 = p33 * b31 + p34 * b41 + p35 * b51;
                const pb41 = p34 * b31 + p44 * b41 + p45 * b51;
                const pb51 = p35 * b31 + p45 * b41 + p55 * b51;

                const s00 = r0 + b30 * pb30 + b40 * pb40 + b50 * pb50;
                const s01 = b30 * pb31 + b40 * pb41 + b50 * pb51;
                const s11 = r1 + b31 * pb31 + b41 * pb41 + b51 * pb51;

                const invDet = 1.0 / (s00 * s11 - s01 * s01);
                const si00 = s11 * invDet;
                const si01 = -s01 * invDet;
                const si11 = s00 * invDet;

                k00 = si00 * g00 + si01 * g10;
                k01 = si00 * g01 + si01 * g11;
                k02 = si00 * g02 + si01 * g12;
                k03 = si00 * g03 + si01 * g13;
                k04 = si00 * g04 + si01 * g14;
                k05 = si00 * g05 + si01 * g15;

                k10 = si01 * g00 + si11 * g10;
                k11 = si01 * g01 + si11 * g11;
                k12 = si01 * g02 + si11 * g12;
                k13 = si01 * g03 + si11 * g13;
                k14 = si01 * g04 + si11 * g14;
                k15 = si01 * g05 + si11 * g15;

                p00 = q0 + apa00 - (g00 * k00 + g10 * k10);
                p01 = apa01 - (g00 * k01 + g10 * k11);
                p02 = apa02 - (g00 * k02 + g10 * k12);
                p03 = apa03 - (g00 * k03 + g10 * k13);
                p04 = apa04 - (g00 * k04 + g10 * k14);
                p05 = apa05 - (g00 * k05 + g10 * k15);

                p11 = q1 + apa11 - (g01 * k01 + g11 * k11);
                p12 = apa12 - (g01 * k02 + g11 * k12);
                p13 = apa13 - (g01 * k03 + g11 * k13);
                p14 = apa14 - (g01 * k04 + g11 * k14);
                p15 = apa15 - (g01 * k05 + g11 * k15);

                p22 = q2 + apa22 - (g02 * k02 + g12 * k12);
                p23 = apa23 - (g02 * k03 + g12 * k13);
                p24 = apa24 - (g02 * k04 + g12 * k14);
                p25 = apa25 - (g02 * k05 + g12 * k15);

                p33 = q3 + apa33 - (g03 * k03 + g13 * k13);
                p34 = apa34 - (g03 * k04 + g13 * k14);
                p35 = apa35 - (g03 * k05 + g13 * k15);

                p44 = q4 + apa44 - (g04 * k04 + g14 * k14);
                p45 = apa45 - (g04 * k05 + g14 * k15);

                p55 = q5 + apa55 - (g05 * k05 + g15 * k15);
            }

            for (let s = 0; s < horizon; ++s) {
                const sf = s * 0.015625;
                const refX = 0.5 * (1.0 - sf) + 0.15 * pf;
                const refY = -0.3 * sf + 0.1 * (kf - 0.5);

                const e0 = x0 - refX;
                const e1 = x1 - refY;
                const e2 = x2;
                const e3 = x3;
                const e4 = x4;
                const e5 = x5;

                let u0 = -(k00 * e0 + k01 * e1 + k02 * e2 + k03 * e3 + k04 * e4 + k05 * e5);
                let u1 = -(k10 * e0 + k11 * e1 + k12 * e2 + k13 * e3 + k14 * e4 + k15 * e5);
                if (u0 > 4.0) u0 = 4.0;
                else if (u0 < -4.0) u0 = -4.0;
                if (u1 > 3.0) u1 = 3.0;
                else if (u1 < -3.0) u1 = -3.0;

                const stageCost = q0 * e0 * e0 + q1 * e1 * e1 + q2 * e2 * e2 + q3 * e3 * e3 + q4 * e4 * e4 + q5 * e5 * e5 + r0 * u0 * u0 + r1 * u1 * u1;
                totalCost = totalCost + stageCost * dt;

                const distVx = (((k * 13 + s * 29 + pass * 11) & 31) - 15.5) * 0.0008;
                const distOm = (((k * 19 + s * 17 + pass * 23) & 31) - 15.5) * 0.0006;

                const nx0 = x0 + dt * x3;
                const nx1 = x1 + dt * x4;
                const nx2 = x2 + dt * x5;
                const nx3 = a32 * x2 + dv * x3 + b30 * u0 + b31 * u1 + distVx;
                const nx4 = a42 * x2 + dv * x4 + b40 * u0 + b41 * u1;
                const nx5 = a52 * x2 + dw * x5 + b50 * u0 + b51 * u1 + distOm;

                x0 = nx0; x1 = nx1; x2 = nx2;
                x3 = nx3; x4 = nx4; x5 = nx5;
            }

            finalTrace = p00 + p11 + p22 + p33 + p44 + p55;
        }

        outCost[k] = totalCost;
        outTrace[k] = finalTrace;
        outPx[k] = x0;
        outPy[k] = x1;
    }

    let chk = 0n;
    for (let k = 0; k < n; ++k) {
        chk += BigInt(Math.trunc((outCost[k] + outTrace[k] * 0.05 + outPx[k] + outPy[k]) * 100.0));
    }
    console.log(chk.toString());
}

main();
