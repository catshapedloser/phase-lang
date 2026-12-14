use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

enum Task {
    Idle,
    Contrib {
        rank: *const f64,
        out_deg: *const f64,
        contrib: *mut f64,
        n: usize,
    },
    Pull {
        row_ptr: *const usize,
        col_idx: *const usize,
        contrib: *const f64,
        rank_in: *const f64,
        rank_out: *mut f64,
        damping: f64,
        base: f64,
        n: usize,
    },
    Shutdown,
}
unsafe impl Send for Task {}
unsafe impl Sync for Task {}

struct SharedState {
    gen: usize,
    done: usize,
    task: Task,
    partials: Vec<f64>,
}

struct PersistentPool {
    threads: usize,
    state: Arc<(Mutex<SharedState>, Condvar, Condvar)>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl PersistentPool {
    fn new(threads: usize) -> Self {
        let state = Arc::new((
            Mutex::new(SharedState {
                gen: 0,
                done: 0,
                task: Task::Idle,
                partials: vec![0.0; threads],
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || {
                let mut my_gen = 0usize;
                loop {
                    let (lock, cv_work, cv_done) = &*st;
                    let mut guard = lock.lock().unwrap();
                    while guard.gen == my_gen {
                        guard = cv_work.wait(guard).unwrap();
                    }
                    my_gen = guard.gen;
                    let local_diff = match guard.task {
                        Task::Shutdown => return,
                        Task::Idle => 0.0,
                        Task::Contrib {
                            rank,
                            out_deg,
                            contrib,
                            n,
                        } => {
                            let s = (n * tid) / threads;
                            let e = (n * (tid + 1)) / threads;
                            let r_s = unsafe { std::slice::from_raw_parts(rank, n) };
                            let od_s = unsafe { std::slice::from_raw_parts(out_deg, n) };
                            let c_s = unsafe { std::slice::from_raw_parts_mut(contrib, n) };
                            drop(guard);
                            for v in s..e {
                                c_s[v] = r_s[v] / od_s[v];
                            }
                            0.0
                        }
                        Task::Pull {
                            row_ptr,
                            col_idx,
                            contrib,
                            rank_in,
                            rank_out,
                            damping,
                            base,
                            n,
                        } => {
                            let s = (n * tid) / threads;
                            let e = (n * (tid + 1)) / threads;
                            let rp = unsafe { std::slice::from_raw_parts(row_ptr, n + 1) };
                            let m = rp[n];
                            let ci = unsafe { std::slice::from_raw_parts(col_idx, m) };
                            let c_s = unsafe { std::slice::from_raw_parts(contrib, n) };
                            let ri = unsafe { std::slice::from_raw_parts(rank_in, n) };
                            let ro = unsafe { std::slice::from_raw_parts_mut(rank_out, n) };
                            drop(guard);
                            let mut diff = 0.0f64;
                            for u in s..e {
                                let mut sum = 0.0f64;
                                for &v in &ci[rp[u]..rp[u + 1]] {
                                    sum += c_s[v];
                                }
                                let nx = base + damping * sum;
                                diff += (nx - ri[u]).abs();
                                ro[u] = nx;
                            }
                            diff
                        }
                    };
                    let mut guard = lock.lock().unwrap();
                    guard.partials[tid] = local_diff;
                    guard.done += 1;
                    if guard.done == threads {
                        cv_done.notify_one();
                    }
                }
            }));
        }
        Self {
            threads,
            state,
            handles,
        }
    }

    fn run_task(&self, task: Task) -> f64 {
        let (lock, cv_work, cv_done) = &*self.state;
        let mut guard = lock.lock().unwrap();
        guard.task = task;
        guard.done = 0;
        guard.gen += 1;
        cv_work.notify_all();
        while guard.done < self.threads {
            guard = cv_done.wait(guard).unwrap();
        }
        guard.partials.iter().sum()
    }
}

impl Drop for PersistentPool {
    fn drop(&mut self) {
        {
            let (lock, cv_work, _) = &*self.state;
            let mut guard = lock.lock().unwrap();
            guard.task = Task::Shutdown;
            guard.gen += 1;
            cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn main() {
    const N: usize = 3_000_000;
    const M: usize = 31_000_000;
    let threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(15);

    let mut row_ptr = vec![0usize; N + 1];
    let mut col_idx = vec![0usize; M];
    let mut out_deg = vec![0.0f64; N];
    let mut rank_a = vec![1.0f64 / (N as f64); N];
    let mut rank_b = vec![0.0f64; N];
    let mut contrib = vec![0.0f64; N];

    let mut acc_e = 0usize;
    for u in 0..N {
        row_ptr[u] = acc_e;
        let deg: usize = if u % 3 == 0 { 11 } else { 10 };
        for k in 0..deg {
            let v = (u.wrapping_mul(2654435761)
                .wrapping_add(k.wrapping_mul(40503))
                .wrapping_add(17))
                % N;
            col_idx[acc_e + k] = v;
        }
        acc_e += deg;
    }
    row_ptr[N] = acc_e;
    for &v in &col_idx {
        out_deg[v] += 1.0;
    }
    for d in &mut out_deg {
        if *d < 1.0 {
            *d = 1.0;
        }
    }

    let pool = PersistentPool::new(threads);
    let damping = 0.85f64;
    let base = (1.0 - damping) / (N as f64);

    let step = |r_in: &[f64], r_out: &mut [f64], c: &mut [f64]| -> f64 {
        pool.run_task(Task::Contrib {
            rank: r_in.as_ptr(),
            out_deg: out_deg.as_ptr(),
            contrib: c.as_mut_ptr(),
            n: N,
        });
        pool.run_task(Task::Pull {
            row_ptr: row_ptr.as_ptr(),
            col_idx: col_idx.as_ptr(),
            contrib: c.as_ptr(),
            rank_in: r_in.as_ptr(),
            rank_out: r_out.as_mut_ptr(),
            damping,
            base,
            n: N,
        })
    };

    step(&rank_a, &mut rank_b, &mut contrib);
    step(&rank_b, &mut rank_a, &mut contrib);

    let mut last_diff = 0.0;
    let t0 = Instant::now();
    for _ in 0..3 {
        step(&rank_a, &mut rank_b, &mut contrib);
        last_diff = step(&rank_b, &mut rank_a, &mut contrib);
    }
    let per_iter_ms = t0.elapsed().as_secs_f64() * 1000.0 / 6.0;

    let mut chk = 0.0f64;
    for u in (0..N).step_by(1021) {
        chk += rank_a[u];
    }
    println!("{per_iter_ms:.6}");
    println!("{last_diff:.12}");
    println!("{chk:.12}");
}
