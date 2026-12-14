use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::env;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Entity128 {
    px: f32,
    py: f32,
    vx: f32,
    vy: f32,
    ax: f32,
    ay: f32,
    score: f32,
    cold: [u32; 25],
}

fn alloc_128<T>(len: usize) -> (*mut T, Layout) {
    let layout = Layout::from_size_align(len * std::mem::size_of::<T>(), 128).unwrap();
    let ptr = unsafe { alloc_zeroed(layout) as *mut T };
    (ptr, layout)
}

enum EcsTask {
    Idle,
    Soa {
        px: *mut f32,
        py: *mut f32,
        vx: *mut f32,
        vy: *mut f32,
        ax: *const f32,
        ay: *const f32,
        scores: *mut f32,
        w: [f32; 8],
        bias: [f32; 2],
        dt: f32,
        f_bias: f32,
        n: usize,
    },
    Aos {
        ents: *mut Entity128,
        w: [f32; 8],
        bias: [f32; 2],
        dt: f32,
        f_bias: f32,
        n: usize,
    },
    Shutdown,
}
unsafe impl Send for EcsTask {}
unsafe impl Sync for EcsTask {}

struct Shared {
    gen: usize,
    done: usize,
    task: EcsTask,
    partials: Vec<f64>,
}

struct Pool {
    threads: usize,
    state: Arc<(Mutex<Shared>, Condvar, Condvar)>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl Pool {
    fn new(threads: usize) -> Self {
        let state = Arc::new((
            Mutex::new(Shared {
                gen: 0,
                done: 0,
                task: EcsTask::Idle,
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
                    let (lock, cv_w, cv_d) = &*st;
                    let mut g = lock.lock().unwrap();
                    while g.gen == my_gen {
                        g = cv_w.wait(g).unwrap();
                    }
                    my_gen = g.gen;
                    let sum = match g.task {
                        EcsTask::Shutdown => return,
                        EcsTask::Idle => 0.0,
                        EcsTask::Soa {
                            px, py, vx, vy, ax, ay, scores, w, bias, dt, f_bias, n,
                        } => {
                            let s = (n * tid) / threads;
                            let e = (n * (tid + 1)) / threads;
                            let len = e - s;
                            let pxs = unsafe { std::slice::from_raw_parts_mut(px.add(s), len) };
                            let pys = unsafe { std::slice::from_raw_parts_mut(py.add(s), len) };
                            let vxs = unsafe { std::slice::from_raw_parts_mut(vx.add(s), len) };
                            let vys = unsafe { std::slice::from_raw_parts_mut(vy.add(s), len) };
                            let axs = unsafe { std::slice::from_raw_parts(ax.add(s), len) };
                            let ays = unsafe { std::slice::from_raw_parts(ay.add(s), len) };
                            let scs = unsafe { std::slice::from_raw_parts_mut(scores.add(s), len) };
                            drop(g);
                            let mut acc = 0.0f64;
                            for i in 0..len {
                                let nvx = vxs[i] + (axs[i] + f_bias) * dt;
                                let nvy = vys[i] + ays[i] * dt;
                                let npx = pxs[i] + nvx * dt;
                                let npy = pys[i] + nvy * dt;
                                vxs[i] = nvx;
                                vys[i] = nvy;
                                pxs[i] = npx;
                                pys[i] = npy;
                                let z0 = w[0] * npx + w[1] * npy + w[2] * nvx + w[3] * nvy + bias[0];
                                let z1 = w[4] * npx + w[5] * npy + w[6] * nvx + w[7] * nvy + bias[1];
                                let a0 = if z0 > 0.0 { z0 } else { 0.0 };
                                let a1 = if z1 > 0.0 { z1 } else { 0.0 };
                                let sc = a0 + a1;
                                scs[i] = sc;
                                acc += sc as f64;
                            }
                            acc
                        }
                        EcsTask::Aos {
                            ents, w, bias, dt, f_bias, n,
                        } => {
                            let s = (n * tid) / threads;
                            let e = (n * (tid + 1)) / threads;
                            let len = e - s;
                            let slice = unsafe { std::slice::from_raw_parts_mut(ents.add(s), len) };
                            drop(g);
                            let mut acc = 0.0f64;
                            for ent in slice.iter_mut() {
                                let nvx = ent.vx + (ent.ax + f_bias) * dt;
                                let nvy = ent.vy + ent.ay * dt;
                                let npx = ent.px + nvx * dt;
                                let npy = ent.py + nvy * dt;
                                ent.vx = nvx;
                                ent.vy = nvy;
                                ent.px = npx;
                                ent.py = npy;
                                let z0 = w[0] * npx + w[1] * npy + w[2] * nvx + w[3] * nvy + bias[0];
                                let z1 = w[4] * npx + w[5] * npy + w[6] * nvx + w[7] * nvy + bias[1];
                                let a0 = if z0 > 0.0 { z0 } else { 0.0 };
                                let a1 = if z1 > 0.0 { z1 } else { 0.0 };
                                let sc = a0 + a1;
                                ent.score = sc;
                                acc += sc as f64;
                            }
                            acc
                        }
                    };
                    let mut g = lock.lock().unwrap();
                    g.partials[tid] = sum;
                    g.done += 1;
                    if g.done == threads {
                        cv_d.notify_one();
                    }
                }
            }));
        }
        Self { threads, state, handles }
    }

    fn run(&self, task: EcsTask) -> f64 {
        let (lock, cv_w, cv_d) = &*self.state;
        let mut g = lock.lock().unwrap();
        g.task = task;
        g.done = 0;
        g.gen += 1;
        cv_w.notify_all();
        while g.done < self.threads {
            g = cv_d.wait(g).unwrap();
        }
        g.partials.iter().sum()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let (lock, cv_w, _) = &*self.state;
            let mut g = lock.lock().unwrap();
            g.task = EcsTask::Shutdown;
            g.gen += 1;
            cv_w.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn main() {
    let mode = env::args().nth(1).unwrap_or_else(|| "soa".to_string());
    const N: usize = 1_000_000;
    let threads = thread::available_parallelism().map(|p| p.get()).unwrap_or(15);
    let pool = Pool::new(threads);
    let w = [0.5f32, -0.25, 1.0, 0.25, -0.5, 0.75, -0.25, 1.5];
    let bias = [0.125f32, 0.25];
    let dt = 0.016f32;

    if mode == "aos" {
        let (ep, el) = alloc_128::<Entity128>(N);
        let ents = unsafe { std::slice::from_raw_parts_mut(ep, N) };
        for i in 0..N {
            ents[i].px = ((i % 256) as f32) * 0.25;
            ents[i].py = ((256 - (i % 256)) as f32) * 0.125;
            ents[i].vx = 0.5;
            ents[i].vy = -0.25;
            ents[i].ax = 0.125;
            ents[i].ay = -0.0625;
        }
        for _ in 0..5 {
            pool.run(EcsTask::Aos { ents: ep, w, bias, dt, f_bias: 0.0, n: N });
        }
        let mut chk = 0.0f64;
        let t0 = Instant::now();
        for f in 0..60 {
            chk += pool.run(EcsTask::Aos {
                ents: ep, w, bias, dt, f_bias: (f as f32) * 0.001, n: N,
            });
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("{:.6}\n{:.6}\n{:.6}", total_ms / 60.0, total_ms, chk);
        unsafe { dealloc(ep as *mut u8, el); }
    } else {
        let (px, l0) = alloc_128::<f32>(N);
        let (py, l1) = alloc_128::<f32>(N);
        let (vx, l2) = alloc_128::<f32>(N);
        let (vy, l3) = alloc_128::<f32>(N);
        let (ax, l4) = alloc_128::<f32>(N);
        let (ay, l5) = alloc_128::<f32>(N);
        let (sc, l6) = alloc_128::<f32>(N);
        unsafe {
            for i in 0..N {
                *px.add(i) = ((i % 256) as f32) * 0.25;
                *py.add(i) = ((256 - (i % 256)) as f32) * 0.125;
                *vx.add(i) = 0.5;
                *vy.add(i) = -0.25;
                *ax.add(i) = 0.125;
                *ay.add(i) = -0.0625;
            }
        }
        for _ in 0..5 {
            pool.run(EcsTask::Soa {
                px, py, vx, vy, ax, ay, scores: sc, w, bias, dt, f_bias: 0.0, n: N,
            });
        }
        let mut chk = 0.0f64;
        let t0 = Instant::now();
        for f in 0..60 {
            chk += pool.run(EcsTask::Soa {
                px, py, vx, vy, ax, ay, scores: sc, w, bias, dt, f_bias: (f as f32) * 0.001, n: N,
            });
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("{:.6}\n{:.6}\n{:.6}", total_ms / 60.0, total_ms, chk);
        unsafe {
            dealloc(px as *mut u8, l0);
            dealloc(py as *mut u8, l1);
            dealloc(vx as *mut u8, l2);
            dealloc(vy as *mut u8, l3);
            dealloc(ax as *mut u8, l4);
            dealloc(ay as *mut u8, l5);
            dealloc(sc as *mut u8, l6);
        }
    }
}
