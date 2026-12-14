use std::env;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const D: usize = 4096;

#[derive(Clone, Copy)]
struct JobSpec {
    kind: u8, // 0=fwd, 1=bwd_dx, 2=bwd_dw
    batch: usize,
    x_ptr: usize,
    w_ptr: usize,
    dy_ptr: usize,
    y_ptr: usize,
    dx_ptr: usize,
    dw_ptr: usize,
}

struct PoolShared {
    epoch: AtomicUsize,
    done_count: AtomicUsize,
    stop: AtomicBool,
    threads: usize,
    job: std::cell::UnsafeCell<JobSpec>,
}

unsafe impl Sync for PoolShared {}

fn run_task(job: &JobSpec, tid: usize, threads: usize) {
    unsafe {
        let x = std::slice::from_raw_parts(job.x_ptr as *const f32, job.batch * D);
        let w = std::slice::from_raw_parts(job.w_ptr as *const f32, D * D);
        let dy = std::slice::from_raw_parts(job.dy_ptr as *const f32, job.batch * D);
        let y = std::slice::from_raw_parts_mut(job.y_ptr as *mut f32, job.batch * D);
        let dx = std::slice::from_raw_parts_mut(job.dx_ptr as *mut f32, job.batch * D);
        let dw = std::slice::from_raw_parts_mut(job.dw_ptr as *mut f32, D * D);

        let chunk = D.div_ceil(threads);
        let lo = (tid * chunk).min(D);
        let hi = ((tid + 1) * chunk).min(D);
        if lo >= hi {
            return;
        }

        if job.batch == 1 {
            match job.kind {
                0 => {
                    // Forward register-tiled: 16 outputs held in registers across all k=0..D!
                    for j in (lo..hi).step_by(16) {
                        let rem = (hi - j).min(16);
                        let mut acc = [0.0f32; 16];
                        for k in 0..D {
                            let xk = x[k];
                            let wrow = &w[k * D + j..k * D + j + rem];
                            for t in 0..rem {
                                acc[t] += xk * wrow[t];
                            }
                        }
                        y[j..j + rem].copy_from_slice(&acc[..rem]);
                    }
                }
                1 => {
                    for k in lo..hi {
                        let wrow = &w[k * D..(k + 1) * D];
                        let mut a0 = 0.0f32;
                        let mut a1 = 0.0f32;
                        let mut a2 = 0.0f32;
                        let mut a3 = 0.0f32;
                        let mut j = 0;
                        while j + 4 <= D {
                            a0 += dy[j] * wrow[j];
                            a1 += dy[j + 1] * wrow[j + 1];
                            a2 += dy[j + 2] * wrow[j + 2];
                            a3 += dy[j + 3] * wrow[j + 3];
                            j += 4;
                        }
                        dx[k] = (a0 + a1) + (a2 + a3);
                    }
                }
                _ => {
                    for k in lo..hi {
                        let xk = x[k];
                        let dwr = &mut dw[k * D..(k + 1) * D];
                        for j in 0..D {
                            dwr[j] = xk * dy[j];
                        }
                    }
                }
            }
        } else {
            // batch = 64: cache-blocked across 8 batch rows per k-tile (no 64x re-reads of W!)
            match job.kind {
                0 => {
                    for b in 0..job.batch {
                        y[b * D + lo..b * D + hi].fill(0.0);
                    }
                    let bk = 64usize;
                    for b0 in (0..job.batch).step_by(8) {
                        for kb in (0..D).step_by(bk) {
                            for k in kb..(kb + bk) {
                                let wrow = &w[k * D + lo..k * D + hi];
                                let len = hi - lo;
                                let x0 = x[(b0 + 0) * D + k];
                                let x1 = x[(b0 + 1) * D + k];
                                let x2 = x[(b0 + 2) * D + k];
                                let x3 = x[(b0 + 3) * D + k];
                                let x4 = x[(b0 + 4) * D + k];
                                let x5 = x[(b0 + 5) * D + k];
                                let x6 = x[(b0 + 6) * D + k];
                                let x7 = x[(b0 + 7) * D + k];
                                let mut rows = y[b0 * D..].chunks_exact_mut(D);
                                let y0 = &mut rows.next().unwrap()[lo..hi];
                                let y1 = &mut rows.next().unwrap()[lo..hi];
                                let y2 = &mut rows.next().unwrap()[lo..hi];
                                let y3 = &mut rows.next().unwrap()[lo..hi];
                                let y4 = &mut rows.next().unwrap()[lo..hi];
                                let y5 = &mut rows.next().unwrap()[lo..hi];
                                let y6 = &mut rows.next().unwrap()[lo..hi];
                                let y7 = &mut rows.next().unwrap()[lo..hi];
                                for idx in 0..len {
                                    let wv = wrow[idx];
                                    y0[idx] += x0 * wv;
                                    y1[idx] += x1 * wv;
                                    y2[idx] += x2 * wv;
                                    y3[idx] += x3 * wv;
                                    y4[idx] += x4 * wv;
                                    y5[idx] += x5 * wv;
                                    y6[idx] += x6 * wv;
                                    y7[idx] += x7 * wv;
                                }
                            }
                        }
                    }
                }
                1 => {
                    for k in lo..hi {
                        let wrow = &w[k * D..(k + 1) * D];
                        for k in (0..D).step_by(64) {
                            // Wait: process full j row with 4 independent accumulators per row for NEON auto-vec
                            let _ = k;
                            break;
                        }
                        for b0 in (0..job.batch).step_by(4) {
                            let d0 = &dy[(b0 + 0) * D..(b0 + 0) * D + D];
                            let d1 = &dy[(b0 + 1) * D..(b0 + 1) * D + D];
                            let d2 = &dy[(b0 + 2) * D..(b0 + 2) * D + D];
                            let d3 = &dy[(b0 + 3) * D..(b0 + 3) * D + D];
                            let mut a0 = [0.0f32; 4];
                            let mut a1 = [0.0f32; 4];
                            let mut a2 = [0.0f32; 4];
                            let mut a3 = [0.0f32; 4];
                            for ((wc, c0), ((c1, c2), c3)) in wrow
                                .chunks_exact(4)
                                .zip(d0.chunks_exact(4))
                                .zip(d1.chunks_exact(4).zip(d2.chunks_exact(4)).zip(d3.chunks_exact(4)))
                            {
                                for lane in 0..4 {
                                    let wv = wc[lane];
                                    a0[lane] += c0[lane] * wv;
                                    a1[lane] += c1[lane] * wv;
                                    a2[lane] += c2[lane] * wv;
                                    a3[lane] += c3[lane] * wv;
                                }
                            }
                            dx[(b0 + 0) * D + k] = (a0[0] + a0[1]) + (a0[2] + a0[3]);
                            dx[(b0 + 1) * D + k] = (a1[0] + a1[1]) + (a1[2] + a1[3]);
                            dx[(b0 + 2) * D + k] = (a2[0] + a2[1]) + (a2[2] + a2[3]);
                            dx[(b0 + 3) * D + k] = (a3[0] + a3[1]) + (a3[2] + a3[3]);
                        }
                    }
                }
                _ => {
                    for k in lo..hi {
                        let dwr = &mut dw[k * D..(k + 1) * D];
                        dwr.fill(0.0);
                        for b0 in (0..job.batch).step_by(4) {
                            let x0 = x[(b0 + 0) * D + k];
                            let x1 = x[(b0 + 1) * D + k];
                            let x2 = x[(b0 + 2) * D + k];
                            let x3 = x[(b0 + 3) * D + k];
                            let dy0 = &dy[(b0 + 0) * D..(b0 + 1) * D];
                            let dy1 = &dy[(b0 + 1) * D..(b0 + 2) * D];
                            let dy2 = &dy[(b0 + 2) * D..(b0 + 3) * D];
                            let dy3 = &dy[(b0 + 3) * D..(b0 + 4) * D];
                            for j in 0..D {
                                dwr[j] += x0 * dy0[j] + x1 * dy1[j] + x2 * dy2[j] + x3 * dy3[j];
                            }
                        }
                    }
                }
            }
        }
    }
}

struct PersistentPool {
    shared: Arc<PoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl PersistentPool {
    fn new(threads: usize) -> Self {
        let dummy = JobSpec {
            kind: 0,
            batch: 1,
            x_ptr: 0,
            w_ptr: 0,
            dy_ptr: 0,
            y_ptr: 0,
            dx_ptr: 0,
            dw_ptr: 0,
        };
        let shared = Arc::new(PoolShared {
            epoch: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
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
                        thread::yield_now();
                    }
                    let job = unsafe { *s.job.get() };
                    run_task(&job, tid, s.threads);
                    s.done_count.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, handles }
    }

    fn dispatch(&self, job: JobSpec) {
        unsafe {
            *self.shared.job.get() = job;
        }
        self.shared.done_count.store(0, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        run_task(&job, 0, self.shared.threads);
        while self.shared.done_count.load(Ordering::Acquire) < self.shared.threads - 1 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for PersistentPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn forward_backward_pool(
    pool: &PersistentPool,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    y: &mut [f32],
    dx: &mut [f32],
    dw: &mut [f32],
    batch: usize,
) {
    let mut job = JobSpec {
        kind: 0,
        batch,
        x_ptr: x.as_ptr() as usize,
        w_ptr: w.as_ptr() as usize,
        dy_ptr: dy.as_ptr() as usize,
        y_ptr: y.as_mut_ptr() as usize,
        dx_ptr: dx.as_mut_ptr() as usize,
        dw_ptr: dw.as_mut_ptr() as usize,
    };
    pool.dispatch(job);
    job.kind = 1;
    pool.dispatch(job);
    job.kind = 2;
    pool.dispatch(job);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let batch: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let threads = 15usize;
    let w: Vec<f32> = (0..D * D).map(|i| ((i % 19) as f32) * 0.01 - 0.09).collect();
    let x: Vec<f32> = (0..batch * D).map(|i| ((i % 13) as f32) * 0.05 - 0.3).collect();
    let dy: Vec<f32> = (0..batch * D).map(|i| ((i % 7) as f32) * 0.05 - 0.15).collect();
    let mut y = vec![0.0f32; batch * D];
    let mut dx = vec![0.0f32; batch * D];
    let mut dw = vec![0.0f32; D * D];

    let pool = PersistentPool::new(threads);
    forward_backward_pool(&pool, &x, &w, &dy, &mut y, &mut dx, &mut dw, batch);

    let iters = if batch == 1 { 40 } else { 8 };
    let mut chk = 0.0f64;
    let t0 = Instant::now();
    for _ in 0..iters {
        forward_backward_pool(&pool, &x, &w, &dy, &mut y, &mut dx, &mut dw, batch);
        chk += y[0] as f64 + dx[0] as f64;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("{:.6}", ms);
    println!("{}", D * D);
    println!("{:.6}", chk);
}
