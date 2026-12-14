use std::f64::consts::FRAC_1_SQRT_2;
use std::thread;

pub fn vqe_ansatz_qasm(theta: f64) -> String {
    format!(
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nbit[2] c;\nh q[0];\nrz({theta}) q[0];\ncx q[0], q[1];\nh q[0];\nh q[1];\nc = measure q;\n"
    )
}

#[derive(Clone, Copy)]
struct C64(f64, f64);

impl C64 {
    fn mul(self, rhs: C64) -> C64 {
        C64(self.0 * rhs.0 - self.1 * rhs.1, self.0 * rhs.1 + self.1 * rhs.0)
    }
    fn norm2(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}

fn apply_h(psi: &mut [C64; 4], q: usize) {
    let bit = 1usize << (1 - q);
    for i in 0..4 {
        if (i & bit) == 0 {
            let j = i | bit;
            let a = psi[i];
            let b = psi[j];
            psi[i] = C64((a.0 + b.0) * FRAC_1_SQRT_2, (a.1 + b.1) * FRAC_1_SQRT_2);
            psi[j] = C64((a.0 - b.0) * FRAC_1_SQRT_2, (a.1 - b.1) * FRAC_1_SQRT_2);
        }
    }
}

fn apply_rz(psi: &mut [C64; 4], q: usize, theta: f64) {
    let bit = 1usize << (1 - q);
    let (s, c) = (0.5 * theta).sin_cos();
    let p0 = C64(c, -s);
    let p1 = C64(c, s);
    for (i, amp) in psi.iter_mut().enumerate() {
        *amp = amp.mul(if (i & bit) == 0 { p0 } else { p1 });
    }
}

fn apply_cnot(psi: &mut [C64; 4]) {
    psi.swap(2, 3);
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn simulate_probs(theta: f64) -> [f64; 4] {
    let mut psi = [C64(1.0, 0.0), C64(0.0, 0.0), C64(0.0, 0.0), C64(0.0, 0.0)];
    apply_h(&mut psi, 0);
    apply_rz(&mut psi, 0, theta);
    apply_cnot(&mut psi);
    apply_h(&mut psi, 0);
    apply_h(&mut psi, 1);
    [psi[0].norm2(), psi[1].norm2(), psi[2].norm2(), psi[3].norm2()]
}

fn sample_state(probs: &[f64; 4], seed: u64) -> [bool; 2] {
    let u = ((splitmix64(seed) >> 11) as f64) / ((1u64 << 53) as f64);
    let mut cdf = 0.0;
    let mut outcome = 3usize;
    for (idx, &p) in probs.iter().enumerate() {
        cdf += p;
        if u < cdf {
            outcome = idx;
            break;
        }
    }
    [(outcome & 2) != 0, (outcome & 1) != 0]
}

pub fn estimate_zz(theta: f64, shots: usize) -> f64 {
    assert!(shots > 0);
    let probs = simulate_probs(theta);
    let threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(4).min(shots);
    let chunk = (shots + threads - 1) / threads;
    let total: f64 = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let lo = t * chunk;
            let hi = (lo + chunk).min(shots);
            if lo >= hi {
                break;
            }
            handles.push(s.spawn(move || {
                let mut acc = 0.0;
                for idx in lo..hi {
                    let bits = sample_state(&probs, idx as u64 + 1);
                    acc += if bits[0] == bits[1] { 1.0 } else { -1.0 };
                }
                acc
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    total / (shots as f64)
}

pub fn vqe_step(theta: f64, lr: f64, shots: usize) -> f64 {
    assert!(shots > 0);
    let shift = std::f64::consts::FRAC_PI_2;
    let g = 0.5 * (estimate_zz(theta + shift, shots) - estimate_zz(theta - shift, shots));
    theta - lr * g
}
