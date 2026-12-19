const N: usize = 2048;
const STEPS: usize = 40;

fn init_bodies(
    px: &mut [f64],
    py: &mut [f64],
    pz: &mut [f64],
    vx: &mut [f64],
    vy: &mut [f64],
    vz: &mut [f64],
    mass: &mut [f64],
) {
    let mut s: i64 = 123456789;
    let inv: f64 = 1.0 / 2147483648.0;
    for i in 0..N {
        s = (s * 1664525 + 1013904223) & 2147483647;
        px[i] = (s as f64) * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        py[i] = (s as f64) * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        pz[i] = (s as f64) * inv * 10.0 - 5.0;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vx[i] = (s as f64) * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vy[i] = (s as f64) * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        vz[i] = (s as f64) * inv * 0.2 - 0.1;
        s = (s * 1664525 + 1013904223) & 2147483647;
        mass[i] = 0.5 + (s as f64) * inv * 1.5;
    }
}

fn compute_accelerations(
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    mass: &[f64],
    ax: &mut [f64],
    ay: &mut [f64],
    az: &mut [f64],
) {
    for i in 0..N {
        let xi = px[i];
        let yi = py[i];
        let zi = pz[i];
        let mut fx = 0.0f64;
        let mut fy = 0.0f64;
        let mut fz = 0.0f64;
        for j in 0..N {
            let dx = px[j] - xi;
            let dy = py[j] - yi;
            let dz = pz[j] - zi;
            let r2 = dx * dx + dy * dy + dz * dz + 0.01;
            let inv_r = 1.0 / r2.sqrt();
            let inv_r3 = inv_r * inv_r * inv_r;
            let f = mass[j] * inv_r3;
            fx += dx * f;
            fy += dy * f;
            fz += dz * f;
        }
        ax[i] = fx;
        ay[i] = fy;
        az[i] = fz;
    }
}

fn integrate_bodies(
    px: &mut [f64],
    py: &mut [f64],
    pz: &mut [f64],
    vx: &mut [f64],
    vy: &mut [f64],
    vz: &mut [f64],
    ax: &[f64],
    ay: &[f64],
    az: &[f64],
) {
    for i in 0..N {
        let vxi = vx[i] + ax[i] * 0.005;
        let vyi = vy[i] + ay[i] * 0.005;
        let vzi = vz[i] + az[i] * 0.005;
        vx[i] = vxi;
        vy[i] = vyi;
        vz[i] = vzi;
        px[i] += vxi * 0.005;
        py[i] += vyi * 0.005;
        pz[i] += vzi * 0.005;
    }
}

fn checksum_bodies(px: &[f64], py: &[f64], pz: &[f64]) -> i64 {
    let mut sum: i64 = 0;
    for i in 0..N {
        let qx = (px[i] * 1000.0).floor() as i64;
        let qy = (py[i] * 1000.0).floor() as i64;
        let qz = (pz[i] * 1000.0).floor() as i64;
        sum += qx + qy + qz;
    }
    sum
}

fn main() {
    let mut px = vec![0.0f64; N];
    let mut py = vec![0.0f64; N];
    let mut pz = vec![0.0f64; N];
    let mut vx = vec![0.0f64; N];
    let mut vy = vec![0.0f64; N];
    let mut vz = vec![0.0f64; N];
    let mut ax = vec![0.0f64; N];
    let mut ay = vec![0.0f64; N];
    let mut az = vec![0.0f64; N];
    let mut mass = vec![0.0f64; N];

    init_bodies(&mut px, &mut py, &mut pz, &mut vx, &mut vy, &mut vz, &mut mass);

    for _step in 0..STEPS {
        compute_accelerations(&px, &py, &pz, &mass, &mut ax, &mut ay, &mut az);
        integrate_bodies(&mut px, &mut py, &mut pz, &mut vx, &mut vy, &mut vz, &ax, &ay, &az);
    }

    println!("{}", checksum_bodies(&px, &py, &pz));
}
