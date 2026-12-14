use std::env;
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const THREADS: usize = 15;

#[derive(Clone, Copy)]
struct SvJob {
    kind: u8, // 0=1q, 1=cnot, 2=reduce
    st_ptr: usize,
    n_amps: usize,
    q_or_ctrl: usize,
    targ: usize,
    u00: (f64, f64),
    u01: (f64, f64),
    u10: (f64, f64),
    u11: (f64, f64),
    m_last: usize,
    part_ptr: usize,
}

struct SvPoolShared {
    epoch: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    threads: usize,
    job: std::cell::UnsafeCell<SvJob>,
}

unsafe impl Sync for SvPoolShared {}

fn run_worker_job(job: &SvJob, tid: usize, threads: usize) {
    unsafe {
        let st = std::slice::from_raw_parts_mut(job.st_ptr as *mut (f64, f64), job.n_amps);
        match job.kind {
            0 => {
                let step = 1usize << job.q_or_ctrl;
                let lo_mask = step - 1;
                let n_pairs = job.n_amps >> 1;
                let mut p = (n_pairs * tid) / threads;
                let p_hi = (n_pairs * (tid + 1)) / threads;
                let (u00, u01, u10, u11) = (job.u00, job.u01, job.u10, job.u11);
                while p < p_hi {
                    let in_blk = p & lo_mask;
                    let mut run = step - in_blk;
                    if p + run > p_hi {
                        run = p_hi - p;
                    }
                    let base0 = ((p & !lo_mask) << 1) | in_blk;
                    let base1 = base0 + step;
                    for k in 0..run {
                        let (r0, j0) = st[base0 + k];
                        let (r1, j1) = st[base1 + k];
                        st[base0 + k] = (
                            u00.0 * r0 - u00.1 * j0 + u01.0 * r1 - u01.1 * j1,
                            u00.0 * j0 + u00.1 * r0 + u01.0 * j1 + u01.1 * r1,
                        );
                        st[base1 + k] = (
                            u10.0 * r0 - u10.1 * j0 + u11.0 * r1 - u11.1 * j1,
                            u10.0 * j0 + u10.1 * r0 + u11.0 * j1 + u11.1 * r1,
                        );
                    }
                    p += run;
                }
            }
            1 => {
                let cm = 1usize << job.q_or_ctrl;
                let tm = 1usize << job.targ;
                let lo = (job.n_amps * tid) / threads;
                let hi = (job.n_amps * (tid + 1)) / threads;
                for i in lo..hi {
                    if (i & cm) != 0 && (i & tm) == 0 {
                        st.swap(i, i | tm);
                    }
                }
            }
            _ => {
                let lo = (job.n_amps * tid) / threads;
                let hi = (job.n_amps * (tid + 1)) / threads;
                let m_last = job.m_last;
                let mut ln2 = 0.0f64;
                let mut lzz = 0.0f64;
                for i in lo..hi {
                    let (r, j) = st[i];
                    let p = r * r + j * j;
                    ln2 += p;
                    let b0 = (i & 1) != 0;
                    let bl = (i & m_last) != 0;
                    lzz += if b0 == bl { p } else { -p };
                }
                let parts = std::slice::from_raw_parts_mut(job.part_ptr as *mut (f64, f64), threads);
                parts[tid] = (ln2, lzz);
            }
        }
    }
}

struct SvPool {
    shared: Arc<SvPoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl SvPool {
    fn new(threads: usize) -> Self {
        let dummy = SvJob {
            kind: 0,
            st_ptr: 0,
            n_amps: 0,
            q_or_ctrl: 0,
            targ: 0,
            u00: (0.0, 0.0),
            u01: (0.0, 0.0),
            u10: (0.0, 0.0),
            u11: (0.0, 0.0),
            m_last: 0,
            part_ptr: 0,
        };
        let shared = Arc::new(SvPoolShared {
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            threads,
            job: std::cell::UnsafeCell::new(dummy),
        });
        let mut handles = Vec::with_capacity(threads - 1);
        for tid in 1..threads {
            let s = shared.clone();
            handles.push(thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    loop {
                        if s.stop.load(Ordering::Acquire) {
                            return;
                        }
                        let cur = s.epoch.load(Ordering::Acquire);
                        if cur != seen {
                            seen = cur;
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    let job = unsafe { *s.job.get() };
                    run_worker_job(&job, tid, s.threads);
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, handles }
    }

    fn dispatch(&self, job: SvJob) {
        unsafe {
            *self.shared.job.get() = job;
        }
        self.shared.done.store(0, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        run_worker_job(&job, 0, self.shared.threads);
        while self.shared.done.load(Ordering::Acquire) < self.shared.threads - 1 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for SvPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn run_circuit(pool: &SvPool, st: &mut [(f64, f64)], n: usize) -> (f64, f64) {
    st.fill((0.0, 0.0));
    st[0] = (1.0, 0.0);
    let n_amps = st.len();
    let st_ptr = st.as_mut_ptr() as usize;
    let s2 = FRAC_1_SQRT_2;
    for q in 0..n {
        pool.dispatch(SvJob {
            kind: 0,
            st_ptr,
            n_amps,
            q_or_ctrl: q,
            targ: 0,
            u00: (s2, 0.0),
            u01: (s2, 0.0),
            u10: (s2, 0.0),
            u11: (-s2, 0.0),
            m_last: 0,
            part_ptr: 0,
        });
    }
    for layer in 0..4 {
        for q in 0..n {
            let thy = 0.31 * ((q + 1) as f64) + 0.17 * (layer as f64);
            let thz = -0.23 * ((q + 1) as f64) + 0.11 * (layer as f64);
            let (sy, cy) = (0.5 * thy).sin_cos();
            let (sz, cz) = (0.5 * thz).sin_cos();
            // Fuse Rz(thz) * Ry(thy) into a single 1Q unitary sweep
            pool.dispatch(SvJob {
                kind: 0,
                st_ptr,
                n_amps,
                q_or_ctrl: q,
                targ: 0,
                u00: (cz * cy, -sz * cy),
                u01: (cz * (-sy), -sz * (-sy)),
                u10: (cz * sy, sz * sy),
                u11: (cz * cy, sz * cy),
                m_last: 0,
                part_ptr: 0,
            });
        }
        let mut q = layer % 2;
        while q + 1 < n {
            pool.dispatch(SvJob {
                kind: 1,
                st_ptr,
                n_amps,
                q_or_ctrl: q,
                targ: q + 1,
                u00: (0.0, 0.0),
                u01: (0.0, 0.0),
                u10: (0.0, 0.0),
                u11: (0.0, 0.0),
                m_last: 0,
                part_ptr: 0,
            });
            q += 2;
        }
    }
    let mut parts = [(0.0f64, 0.0f64); THREADS];
    pool.dispatch(SvJob {
        kind: 2,
        st_ptr,
        n_amps,
        q_or_ctrl: 0,
        targ: 0,
        u00: (0.0, 0.0),
        u01: (0.0, 0.0),
        u10: (0.0, 0.0),
        u11: (0.0, 0.0),
        m_last: 1usize << (n - 1),
        part_ptr: parts.as_mut_ptr() as usize,
    });
    let mut norm2 = 0.0f64;
    let mut zz = 0.0f64;
    for (pn, pz) in parts {
        norm2 += pn;
        zz += pz;
    }
    (norm2, zz)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(24);
    let n_amps = 1usize << n;
    let mut st = vec![(0.0f64, 0.0f64); n_amps];
    let pool = SvPool::new(THREADS);
    let _ = run_circuit(&pool, &mut st, n);
    let iters = if n >= 26 { 1 } else { 2 };
    let t0 = Instant::now();
    let mut norm2 = 0.0;
    let mut zz = 0.0;
    for _ in 0..iters {
        let (n2, z) = run_circuit(&pool, &mut st, n);
        norm2 = n2;
        zz = z;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("{:.6}", ms);
    println!("{:.15}", norm2);
    println!("0.0");
    println!("{:.15}", zz);
    println!("{}", n_amps * 16);
}
