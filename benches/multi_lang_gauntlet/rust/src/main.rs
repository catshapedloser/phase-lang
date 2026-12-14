// Wave 9 Track 9A — Zero-Defect Symmetric 6-Language Rosetta Suite (Rust 1.100.1 Reference)
// Location: benches/multi_lang_gauntlet/rust/
// Build: RUSTFLAGS="-C target-cpu=native" cargo build --release (opt-level=3, lto=thin)
#![allow(clippy::needless_range_loop)]
use std::arch::aarch64::*;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

const THREADS: usize = 15;
const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x00000100000001b3;
const QOS_CLASS_USER_INTERACTIVE: isize = 0x21;

extern "C" {
    fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
    fn dispatch_apply_f(
        iterations: usize,
        queue: *mut c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void, usize),
    );
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Sched {
    Single,
    Gcd,
    Pool,
}

#[inline(always)]
fn fnv1a_u64(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(FNV_PRIME)
}
#[inline(always)]
fn f64_bits_norm(v: f64) -> u64 {
    if v == 0.0 { 0 } else { v.to_bits() }
}
#[inline(always)]
fn f32_bits_norm(v: f32) -> u32 {
    if v == 0.0 { 0 } else { v.to_bits() }
}
#[inline(always)]
fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

fn emit_result(variant: &str, mut times: Vec<f64>, chk: u64) {
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[times.len() / 2];
    let mn = times[0];
    let mx = times[times.len() - 1];
    println!("RESULT {} {:.4} {:.4} {:.4} 0x{:016x} {}", variant, med, mn, mx, chk, times.len());
}

// Persistent 15-thread hybrid atomic-spin + condvar pool (100% symmetric with C++20 PersistentPool)
struct PoolShared {
    func: AtomicPtr<()>,
    invoke: AtomicPtr<()>,
    gen_fast: AtomicUsize,
    waiters: AtomicUsize,
    mu: Mutex<()>,
    cv_start: Condvar,
    done: AtomicUsize,
    stop: AtomicBool,
}
struct PersistentPool {
    shared: Arc<PoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}
impl PersistentPool {
    fn new() -> Self {
        let shared = Arc::new(PoolShared {
            func: AtomicPtr::new(std::ptr::null_mut()),
            invoke: AtomicPtr::new(std::ptr::null_mut()),
            gen_fast: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            mu: Mutex::new(()),
            cv_start: Condvar::new(),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(THREADS - 1);
        for tid in 1..THREADS {
            let s = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut my_gen = 0usize;
                loop {
                    let mut spins = 0u32;
                    let mut cur = s.gen_fast.load(Ordering::Acquire);
                    while cur == my_gen {
                        if s.stop.load(Ordering::Acquire) { return; }
                        if spins < 8000 {
                            std::hint::spin_loop();
                            spins += 1;
                            cur = s.gen_fast.load(Ordering::Acquire);
                        } else {
                            let mut g = s.mu.lock().unwrap();
                            s.waiters.fetch_add(1, Ordering::SeqCst);
                            cur = s.gen_fast.load(Ordering::SeqCst);
                            while cur == my_gen && !s.stop.load(Ordering::Acquire) {
                                g = s.cv_start.wait(g).unwrap();
                                cur = s.gen_fast.load(Ordering::SeqCst);
                            }
                            s.waiters.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                    if s.stop.load(Ordering::Acquire) { return; }
                    my_gen = cur;
                    let inv: fn(*const (), usize) = unsafe { std::mem::transmute(s.invoke.load(Ordering::Acquire)) };
                    let fptr = s.func.load(Ordering::Acquire) as *const ();
                    inv(fptr, tid);
                    s.done.fetch_add(1, Ordering::AcqRel);
                }
            }));
        }
        Self { shared, workers }
    }
    fn parallel_for<F: Fn(usize) + Sync>(&self, f: F) {
        fn tramp<F: Fn(usize) + Sync>(ptr: *const (), tid: usize) {
            unsafe { (&*(ptr as *const F))(tid) }
        }
        self.shared.func.store(&f as *const F as *mut (), Ordering::Release);
        self.shared.invoke.store(tramp::<F> as *mut (), Ordering::Release);
        self.shared.done.store(0, Ordering::Release);
        let next = self.shared.gen_fast.load(Ordering::Relaxed) + 1;
        self.shared.gen_fast.store(next, Ordering::SeqCst);
        if self.shared.waiters.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv_start.notify_all();
        }
        f(0);
        while self.shared.done.load(Ordering::Acquire) < THREADS - 1 {
            std::hint::spin_loop();
        }
    }
}
impl Drop for PersistentPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.gen_fast.fetch_add(1, Ordering::SeqCst);
        {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv_start.notify_all();
        }
        for w in self.workers.drain(..) { let _ = w.join(); }
    }
}

fn dispatch_15c<F: Fn(usize) + Sync>(sched: Sched, q: *mut c_void, pool: Option<&PersistentPool>, f: F) {
    if sched == Sched::Pool {
        pool.unwrap().parallel_for(f);
    } else {
        extern "C" fn tramp<F: Fn(usize) + Sync>(ctx: *mut c_void, tid: usize) {
            unsafe { (&*(ctx as *const F))(tid) }
        }
        unsafe {
            dispatch_apply_f(THREADS, q, &f as *const F as *mut c_void, tramp::<F>);
        }
    }
}

#[derive(Copy, Clone)]
struct SyncPtr<T>(*mut T);
impl<T> SyncPtr<T> { #[inline(always)] fn ptr(&self) -> *mut T { self.0 } }
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

// ============================================================================
// R1: 100K-Entity Spatial Physics Swarm Tick (10 ticks)
// ============================================================================
const R1_N: usize = 100_000;
const R1_TICKS: usize = 10;
const R1_CELLS: usize = 4096;

#[derive(Clone, Copy)]
struct EntityAoS {
    px: f64, py: f64, pz: f64,
    vx: f64, vy: f64, vz: f64,
    _mass: f64, _hp: f64,
    _flags: u32, cell: u32,
}

fn init_r1_aos() -> Vec<EntityAoS> {
    let mut e = Vec::with_capacity(R1_N);
    for i in 0..R1_N {
        let h0 = mix32(i as u32 + 1);
        let h1 = mix32(i as u32 + 100_001);
        let h2 = mix32(i as u32 + 200_001);
        let h3 = mix32(i as u32 + 300_001);
        e.push(EntityAoS {
            px: (h0 & 1023) as f64 + ((h0 >> 10) & 15) as f64 * 0.0625,
            py: ((h0 >> 14) & 1023) as f64 + ((h0 >> 24) & 15) as f64 * 0.0625,
            pz: (h1 & 255) as f64 + ((h1 >> 8) & 15) as f64 * 0.0625,
            vx: ((h2 & 63) as f64 - 32.0) * 0.25,
            vy: (((h2 >> 6) & 63) as f64 - 32.0) * 0.25,
            vz: (((h2 >> 12) & 31) as f64 - 16.0) * 0.25,
            _mass: 1.0 + (h3 & 7) as f64 * 0.25,
            _hp: 100.0,
            _flags: h3 & 255,
            cell: 0,
        });
    }
    e
}

fn run_r1_oop_1t(reps: usize, warmup: usize) {
    const DT: f64 = 0.015625; const DRAG: f64 = 0.9921875; const VORTEX: f64 = 0.03125;
    const REPULSE: f64 = 0.0001220703125; const GRAV: f64 = -0.125; const RESTORE_Z: f64 = 0.015625;
    let init_e = init_r1_aos();
    let mut e = init_e.clone();
    let mut grid = [0u32; R1_CELLS];
    let mut times = Vec::with_capacity(reps);
    let mut chk = 0u64;

    for r in 0..(warmup + reps) {
        e.copy_from_slice(&init_e);
        let t0 = Instant::now();
        for _ in 0..R1_TICKS {
            grid.fill(0);
            for ent in e.iter_mut() {
                let cx = ((ent.px * 0.0625) as i32 as u32) & 63;
                let cy = ((ent.py * 0.0625) as i32 as u32) & 63;
                let c = (cy << 6) | cx;
                ent.cell = c;
                grid[c as usize] += 1;
            }
            for ent in e.iter_mut() {
                let density = grid[ent.cell as usize] as f64;
                let dx = ent.px - 512.0;
                let dy = ent.py - 512.0;
                let ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
                let ay = (dx * VORTEX) + ((dy * density) * REPULSE);
                let az = GRAV - (ent.pz * RESTORE_Z);
                let mut nvx = (ent.vx + (ax * DT)) * DRAG;
                let mut nvy = (ent.vy + (ay * DT)) * DRAG;
                let mut nvz = (ent.vz + (az * DT)) * DRAG;
                let mut npx = ent.px + (nvx * DT);
                let mut npy = ent.py + (nvy * DT);
                let mut npz = ent.pz + (nvz * DT);
                if npx < 0.0 { npx = -npx; nvx = -nvx * 0.5; }
                else if npx >= 1024.0 { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
                if npy < 0.0 { npy = -npy; nvy = -nvy * 0.5; }
                else if npy >= 1024.0 { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
                if npz < 0.0 { npz = -npz; nvz = -nvz * 0.5; }
                else if npz >= 256.0 { npz = 512.0 - npz; nvz = -nvz * 0.5; }
                ent.px = npx; ent.py = npy; ent.pz = npz;
                ent.vx = nvx; ent.vy = nvy; ent.vz = nvz;
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= warmup { times.push(dt); }
        if r + 1 == warmup + reps {
            let mut h = FNV_OFFSET;
            for ent in &e {
                h = fnv1a_u64(h, f64_bits_norm(ent.px));
                h = fnv1a_u64(h, f64_bits_norm(ent.py));
                h = fnv1a_u64(h, f64_bits_norm(ent.pz));
                h = fnv1a_u64(h, f64_bits_norm(ent.vx));
                h = fnv1a_u64(h, f64_bits_norm(ent.vy));
                h = fnv1a_u64(h, f64_bits_norm(ent.vz));
            }
            for &g in &grid { h = fnv1a_u64(h, g as u64); }
            chk = h;
        }
    }
    emit_result("r1_oop_1t", times, chk);
}

fn run_r1_soa(reps: usize, warmup: usize, sched: Sched, variant: &str) {
    const DT: f64 = 0.015625; const DRAG: f64 = 0.9921875; const VORTEX: f64 = 0.03125;
    const REPULSE: f64 = 0.0001220703125; const GRAV: f64 = -0.125; const RESTORE_Z: f64 = 0.015625;
    // Direct SoA initialization — zero temporary AoS `init_e` allocation!
    let mut ipx = vec![0.0f64; R1_N]; let mut ipy = vec![0.0f64; R1_N]; let mut ipz = vec![0.0f64; R1_N];
    let mut ivx = vec![0.0f64; R1_N]; let mut ivy = vec![0.0f64; R1_N]; let mut ivz = vec![0.0f64; R1_N];
    for i in 0..R1_N {
        let h0 = mix32(i as u32 + 1);
        let h1 = mix32(i as u32 + 100_001);
        let h2 = mix32(i as u32 + 200_001);
        ipx[i] = (h0 & 1023) as f64 + ((h0 >> 10) & 15) as f64 * 0.0625;
        ipy[i] = ((h0 >> 14) & 1023) as f64 + ((h0 >> 24) & 15) as f64 * 0.0625;
        ipz[i] = (h1 & 255) as f64 + ((h1 >> 8) & 15) as f64 * 0.0625;
        ivx[i] = ((h2 & 63) as f64 - 32.0) * 0.25;
        ivy[i] = (((h2 >> 6) & 63) as f64 - 32.0) * 0.25;
        ivz[i] = (((h2 >> 12) & 31) as f64 - 16.0) * 0.25;
    }
    let mut px = vec![0.0f64; R1_N]; let mut py = vec![0.0f64; R1_N]; let mut pz = vec![0.0f64; R1_N];
    let mut vx = vec![0.0f64; R1_N]; let mut vy = vec![0.0f64; R1_N]; let mut vz = vec![0.0f64; R1_N];
    let mut cell = vec![0u32; R1_N];
    let mut grid = [0u32; R1_CELLS];
    let mut tgrid = if sched == Sched::Single { Vec::new() } else { vec![0u32; THREADS * R1_CELLS] };
    let q = if sched == Sched::Gcd { unsafe { dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) } } else { std::ptr::null_mut() };
    let pool = if sched == Sched::Pool { Some(PersistentPool::new()) } else { None };
    let mut times = Vec::with_capacity(reps);
    let mut chk = 0u64;

    for r in 0..(warmup + reps) {
        px.copy_from_slice(&ipx); py.copy_from_slice(&ipy); pz.copy_from_slice(&ipz);
        vx.copy_from_slice(&ivx); vy.copy_from_slice(&ivy); vz.copy_from_slice(&ivz);
        let t0 = Instant::now();
        for _ in 0..R1_TICKS {
            if sched != Sched::Single {
                let pxp = SyncPtr(px.as_mut_ptr()); let pyp = SyncPtr(py.as_mut_ptr()); let pzp = SyncPtr(pz.as_mut_ptr());
                let vxp = SyncPtr(vx.as_mut_ptr()); let vyp = SyncPtr(vy.as_mut_ptr()); let vzp = SyncPtr(vz.as_mut_ptr());
                let cellp = SyncPtr(cell.as_mut_ptr());
                let tgp = SyncPtr(tgrid.as_mut_ptr());
                dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                    let i0 = R1_N * t / THREADS; let i1 = R1_N * (t + 1) / THREADS;
                    let lg = std::slice::from_raw_parts_mut(tgp.ptr().add(t * R1_CELLS), R1_CELLS);
                    lg.fill(0);
                    for i in i0..i1 {
                        let cx = ((*pxp.ptr().add(i) * 0.0625) as i32 as u32) & 63;
                        let cy = ((*pyp.ptr().add(i) * 0.0625) as i32 as u32) & 63;
                        let c = (cy << 6) | cx;
                        *cellp.ptr().add(i) = c;
                        lg[c as usize] += 1;
                    }
                });
                for c in 0..R1_CELLS {
                    let mut sum = 0u32;
                    for t in 0..THREADS { sum += tgrid[t * R1_CELLS + c]; }
                    grid[c] = sum;
                }
                let gp = SyncPtr(grid.as_mut_ptr());
                dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                    let i0 = R1_N * t / THREADS; let i1 = R1_N * (t + 1) / THREADS;
                    for i in i0..i1 {
                        let pxi = *pxp.ptr().add(i); let pyi = *pyp.ptr().add(i); let pzi = *pzp.ptr().add(i);
                        let density = *gp.ptr().add(*cellp.ptr().add(i) as usize) as f64;
                        let dx = pxi - 512.0; let dy = pyi - 512.0;
                        let ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
                        let ay = (dx * VORTEX) + ((dy * density) * REPULSE);
                        let az = GRAV - (pzi * RESTORE_Z);
                        let mut nvx = (*vxp.ptr().add(i) + (ax * DT)) * DRAG;
                        let mut nvy = (*vyp.ptr().add(i) + (ay * DT)) * DRAG;
                        let mut nvz = (*vzp.ptr().add(i) + (az * DT)) * DRAG;
                        let mut npx = pxi + (nvx * DT);
                        let mut npy = pyi + (nvy * DT);
                        let mut npz = pzi + (nvz * DT);
                        if npx < 0.0 { npx = -npx; nvx = -nvx * 0.5; }
                        else if npx >= 1024.0 { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
                        if npy < 0.0 { npy = -npy; nvy = -nvy * 0.5; }
                        else if npy >= 1024.0 { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
                        if npz < 0.0 { npz = -npz; nvz = -nvz * 0.5; }
                        else if npz >= 256.0 { npz = 512.0 - npz; nvz = -nvz * 0.5; }
                        *pxp.ptr().add(i) = npx; *pyp.ptr().add(i) = npy; *pzp.ptr().add(i) = npz;
                        *vxp.ptr().add(i) = nvx; *vyp.ptr().add(i) = nvy; *vzp.ptr().add(i) = nvz;
                    }
                });
            } else {
                grid.fill(0);
                for i in 0..R1_N {
                    let cx = ((px[i] * 0.0625) as i32 as u32) & 63;
                    let cy = ((py[i] * 0.0625) as i32 as u32) & 63;
                    let c = ((cy << 6) | cx) & 4095;
                    cell[i] = c;
                    grid[c as usize] += 1;
                }
                for i in 0..R1_N {
                    let density = grid[(cell[i] & 4095) as usize] as f64;
                    let dx = px[i] - 512.0; let dy = py[i] - 512.0;
                    let ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
                    let ay = (dx * VORTEX) + ((dy * density) * REPULSE);
                    let az = GRAV - (pz[i] * RESTORE_Z);
                    let mut nvx = (vx[i] + (ax * DT)) * DRAG;
                    let mut nvy = (vy[i] + (ay * DT)) * DRAG;
                    let mut nvz = (vz[i] + (az * DT)) * DRAG;
                    let mut npx = px[i] + (nvx * DT);
                    let mut npy = py[i] + (nvy * DT);
                    let mut npz = pz[i] + (nvz * DT);
                    if npx < 0.0 { npx = -npx; nvx = -nvx * 0.5; }
                    else if npx >= 1024.0 { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
                    if npy < 0.0 { npy = -npy; nvy = -nvy * 0.5; }
                    else if npy >= 1024.0 { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
                    if npz < 0.0 { npz = -npz; nvz = -nvz * 0.5; }
                    else if npz >= 256.0 { npz = 512.0 - npz; nvz = -nvz * 0.5; }
                    px[i] = npx; py[i] = npy; pz[i] = npz;
                    vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= warmup { times.push(dt); }
        if r + 1 == warmup + reps {
            let mut h = FNV_OFFSET;
            for i in 0..R1_N {
                h = fnv1a_u64(h, f64_bits_norm(px[i]));
                h = fnv1a_u64(h, f64_bits_norm(py[i]));
                h = fnv1a_u64(h, f64_bits_norm(pz[i]));
                h = fnv1a_u64(h, f64_bits_norm(vx[i]));
                h = fnv1a_u64(h, f64_bits_norm(vy[i]));
                h = fnv1a_u64(h, f64_bits_norm(vz[i]));
            }
            for &g in &grid { h = fnv1a_u64(h, g as u64); }
            chk = h;
        }
    }
    emit_result(variant, times, chk);
}

// ============================================================================
// R2: 4K (4096x4096) 3x3 Stencil Filter + 256-Bin Histogram Analytics
// ============================================================================
const R2_W: usize = 4096;
const R2_H: usize = 4096;
const R2_N: usize = R2_W * R2_H;

fn stencil_rows(img: &[u8], out: *mut u8, hist: &mut [u32; 256], y0: usize, y1: usize) {
    hist.fill(0);
    unsafe {
        let ip = img.as_ptr();
        for y in y0..y1 {
            let row = y * R2_W;
            if y == 0 || y == R2_H - 1 {
                std::ptr::copy_nonoverlapping(ip.add(row), out.add(row), R2_W);
                for x in 0..R2_W { hist[*out.add(row + x) as usize] += 1; }
                continue;
            }
            let b0 = *ip.add(row);
            *out.add(row) = b0; hist[b0 as usize] += 1;
            let r0 = ip.add(row - R2_W);
            let r1 = ip.add(row);
            let r2 = ip.add(row + R2_W);
            let dst = out.add(row);
            for x in 1..(R2_W - 1) {
                let p00 = *r0.add(x - 1) as i32; let p01 = *r0.add(x) as i32; let p02 = *r0.add(x + 1) as i32;
                let p10 = *r1.add(x - 1) as i32; let p11 = *r1.add(x) as i32; let p12 = *r1.add(x + 1) as i32;
                let p20 = *r2.add(x - 1) as i32; let p21 = *r2.add(x) as i32; let p22 = *r2.add(x + 1) as i32;
                let blur = (p00 + (p01 << 1) + p02 + (p10 << 1) + (p11 << 2) + (p12 << 1) + p20 + (p21 << 1) + p22) >> 4;
                let gx = (p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20);
                let gy = (p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02);
                let edge = (gx.abs() + gy.abs()) >> 3;
                let v = blur + edge;
                let px = if v > 255 { 255u8 } else { v as u8 };
                *dst.add(x) = px;
                hist[px as usize] += 1;
            }
            let bl = *ip.add(row + R2_W - 1);
            *out.add(row + R2_W - 1) = bl; hist[bl as usize] += 1;
        }
    }
}

fn run_r2(reps: usize, warmup: usize, sched: Sched, variant: &str) {
    let mut img = vec![0u8; R2_N];
    for i in 0..R2_N { img[i] = ((mix32(i as u32 + 0x12345) >> 16) & 255) as u8; }
    let mut out = vec![0u8; R2_N];
    let mut hist = [0u32; 256];
    let mut thist = if sched == Sched::Single { Vec::new() } else { vec![[0u32; 256]; THREADS] };
    let q = if sched == Sched::Gcd { unsafe { dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) } } else { std::ptr::null_mut() };
    let pool = if sched == Sched::Pool { Some(PersistentPool::new()) } else { None };
    let mut times = Vec::with_capacity(reps);
    let mut chk = 0u64;

    for r in 0..(warmup + reps) {
        let t0 = Instant::now();
        if sched != Sched::Single {
            let outp = SyncPtr(out.as_mut_ptr());
            let thp = SyncPtr(thist.as_mut_ptr());
            dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                let y0 = R2_H * t / THREADS; let y1 = R2_H * (t + 1) / THREADS;
                stencil_rows(&img, outp.ptr(), &mut *thp.ptr().add(t), y0, y1);
            });
            for b in 0..256 {
                let mut s = 0u32;
                for t in 0..THREADS { s += thist[t][b]; }
                hist[b] = s;
            }
        } else {
            stencil_rows(&img, out.as_mut_ptr(), &mut hist, 0, R2_H);
        }
        let mut total_sum = 0u64; let mut bright = 0u64; let mut cum = 0u64; let mut median_bin = 255u64;
        let mut found = false;
        for b in 0..256 {
            let cnt = hist[b] as u64;
            total_sum += (b as u64) * cnt;
            if b >= 200 { bright += cnt; }
            cum += cnt;
            if !found && cum >= (R2_N as u64 / 2) { median_bin = b as u64; found = true; }
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= warmup { times.push(dt); }
        if r + 1 == warmup + reps {
            let mut h = FNV_OFFSET;
            for b in 0..256 { h = fnv1a_u64(h, hist[b] as u64); }
            h = fnv1a_u64(h, total_sum);
            h = fnv1a_u64(h, bright);
            h = fnv1a_u64(h, median_bin);
            let mut idx = 0usize;
            while idx < R2_N { h = fnv1a_u64(h, out[idx] as u64); idx += 1021; }
            chk = h;
        }
    }
    emit_result(variant, times, chk);
}

// ============================================================================
// R3a: ML Dense f32 GEMV (4096x4096, 64 MiB W * x -> y)
// ============================================================================
const R3_M: usize = 4096;
const R3_K: usize = 4096;
const R3_BYTES: usize = R3_K / 4;

#[inline(always)]
unsafe fn dot_f32_neon(wr: *const f32, xp: *const f32) -> f32 {
    let mut a0 = vdupq_n_f32(0.0); let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0); let mut a3 = vdupq_n_f32(0.0);
    let mut c = 0usize;
    while c < R3_K {
        a0 = vfmaq_f32(a0, vld1q_f32(wr.add(c)),      vld1q_f32(xp.add(c)));
        a1 = vfmaq_f32(a1, vld1q_f32(wr.add(c + 4)),  vld1q_f32(xp.add(c + 4)));
        a2 = vfmaq_f32(a2, vld1q_f32(wr.add(c + 8)),  vld1q_f32(xp.add(c + 8)));
        a3 = vfmaq_f32(a3, vld1q_f32(wr.add(c + 12)), vld1q_f32(xp.add(c + 12)));
        c += 16;
    }
    vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
}

fn run_r3_dense(reps: usize, warmup: usize, sched: Sched, variant: &str) {
    let mut w = vec![0.0f32; R3_M * R3_K];
    for i in 0..(R3_M * R3_K) { w[i] = (((mix32(i as u32 + 7) >> 20) & 7) as i32 - 3) as f32 * 0.25; }
    let mut x = vec![0.0f32; R3_K];
    for c in 0..R3_K { x[c] = (((mix32(c as u32 + 99991) >> 20) & 7) as i32 - 3) as f32 * 0.5; }
    let mut y = vec![0.0f32; R3_M];
    let q = if sched == Sched::Gcd { unsafe { dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) } } else { std::ptr::null_mut() };
    let pool = if sched == Sched::Pool { Some(PersistentPool::new()) } else { None };
    let mut times = Vec::with_capacity(reps);
    let mut chk = 0u64;

    for r in 0..(warmup + reps) {
        let t0 = Instant::now();
        if sched != Sched::Single {
            let wp = SyncPtr(w.as_ptr() as *mut f32);
            let xp = SyncPtr(x.as_ptr() as *mut f32);
            let yp = SyncPtr(y.as_mut_ptr());
            dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                let r0 = R3_M * t / THREADS; let r1 = R3_M * (t + 1) / THREADS;
                for row in r0..r1 {
                    *yp.ptr().add(row) = dot_f32_neon(wp.ptr().add(row * R3_K), xp.ptr());
                }
            });
        } else {
            unsafe {
                let wp = w.as_ptr(); let xp = x.as_ptr();
                for row in 0..R3_M { y[row] = dot_f32_neon(wp.add(row * R3_K), xp); }
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= warmup { times.push(dt); }
        if r + 1 == warmup + reps {
            let mut h = FNV_OFFSET;
            for &v in &y { h = fnv1a_u64(h, f32_bits_norm(v) as u64); }
            chk = h;
        }
    }
    emit_result(variant, times, chk);
}

// ============================================================================
// R3b: ML Quantized 2-Bit Packed Ternary GEMV (4 MiB packed W_tern * x_i32)
// ============================================================================
fn build_ternary_lut(x: &[i32], lut: &mut [i32]) {
    const DEC: [i32; 4] = [0, 1, -1, 0];
    for b in 0..R3_BYTES {
        let x0 = x[b * 4]; let x1 = x[b * 4 + 1]; let x2 = x[b * 4 + 2]; let x3 = x[b * 4 + 3];
        let dst = &mut lut[b * 256..(b + 1) * 256];
        for code in 0..256 {
            dst[code] = DEC[code & 3] * x0
                + DEC[(code >> 2) & 3] * x1
                + DEC[(code >> 4) & 3] * x2
                + DEC[(code >> 6) & 3] * x3;
        }
    }
}

fn run_r3_ternary(reps: usize, warmup: usize, mode: &str) {
    let is_sdot = matches!(mode, "r3_ternary_15c_sdot_gcd" | "r3_ternary_15c_sdot_pool");
    let sched = match mode {
        "r3_ternary_15c_gcd" | "r3_ternary_15c_sdot_gcd" => Sched::Gcd,
        "r3_ternary_15c_pool" | "r3_ternary_15c_sdot_pool" => Sched::Pool,
        _ => Sched::Single,
    };

    let mut wt = vec![0u8; R3_M * R3_BYTES];
    for i in 0..(R3_M * R3_BYTES) { wt[i] = ((mix32(i as u32 + 31337) >> 16) & 255) as u8; }
    let mut x = vec![0i32; R3_K];
    for c in 0..R3_K { x[c] = ((mix32(c as u32 + 55555) >> 16) & 255) as i32 - 128; }
    let mut y = vec![0i32; R3_M];
    let mut lut = if is_sdot { Vec::new() } else { vec![0i32; R3_BYTES * 256] };
    let mut x0 = if is_sdot { vec![0i8; R3_BYTES] } else { Vec::new() };
    let mut x1 = if is_sdot { vec![0i8; R3_BYTES] } else { Vec::new() };
    let mut x2 = if is_sdot { vec![0i8; R3_BYTES] } else { Vec::new() };
    let mut x3 = if is_sdot { vec![0i8; R3_BYTES] } else { Vec::new() };
    let q = if sched == Sched::Gcd { unsafe { dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) } } else { std::ptr::null_mut() };
    let pool = if sched == Sched::Pool { Some(PersistentPool::new()) } else { None };
    let mut times = Vec::with_capacity(reps);
    let mut chk = 0u64;

    for r in 0..(warmup + reps) {
        let t0 = Instant::now();
        if is_sdot {
            for b in 0..R3_BYTES {
                x0[b] = x[b * 4] as i8; x1[b] = x[b * 4 + 1] as i8;
                x2[b] = x[b * 4 + 2] as i8; x3[b] = x[b * 4 + 3] as i8;
            }
            let wtp = SyncPtr(wt.as_ptr() as *mut u8);
            let x0p = SyncPtr(x0.as_ptr() as *mut i8); let x1p = SyncPtr(x1.as_ptr() as *mut i8);
            let x2p = SyncPtr(x2.as_ptr() as *mut i8); let x3p = SyncPtr(x3.as_ptr() as *mut i8);
            let yp = SyncPtr(y.as_mut_ptr());
            dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                let r0 = R3_M * t / THREADS; let r1 = R3_M * (t + 1) / THREADS;
                let dec_arr: [i8; 16] = [0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                let lut4 = vld1q_s8(dec_arr.as_ptr());
                let m3 = vdupq_n_u8(3);
                for row in r0..r1 {
                    let wr = wtp.ptr().add(row * R3_BYTES);
                    let mut a0 = vdupq_n_s32(0); let mut a1 = vdupq_n_s32(0);
                    let mut a2 = vdupq_n_s32(0); let mut a3 = vdupq_n_s32(0);
                    let mut b = 0usize;
                    while b < R3_BYTES {
                        let raw = vld1q_u8(wr.add(b));
                        let w0 = vqtbl1q_s8(lut4, vandq_u8(raw, m3));
                        let w1 = vqtbl1q_s8(lut4, vandq_u8(vshrq_n_u8::<2>(raw), m3));
                        let w2 = vqtbl1q_s8(lut4, vandq_u8(vshrq_n_u8::<4>(raw), m3));
                        let w3 = vqtbl1q_s8(lut4, vshrq_n_u8::<6>(raw));
                        a0 = vdotq_s32(a0, w0, vld1q_s8(x0p.ptr().add(b)));
                        a1 = vdotq_s32(a1, w1, vld1q_s8(x1p.ptr().add(b)));
                        a2 = vdotq_s32(a2, w2, vld1q_s8(x2p.ptr().add(b)));
                        a3 = vdotq_s32(a3, w3, vld1q_s8(x3p.ptr().add(b)));
                        b += 16;
                    }
                    *yp.ptr().add(row) = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
                }
            });
        } else if sched == Sched::Single {
            build_ternary_lut(&x, &mut lut);
            unsafe {
                let wtp = wt.as_ptr(); let lutp = lut.as_ptr();
                for row in 0..R3_M {
                    let wr = wtp.add(row * R3_BYTES);
                    let mut s0 = 0i32; let mut s1 = 0i32; let mut s2 = 0i32; let mut s3 = 0i32;
                    let mut b = 0usize;
                    while b < R3_BYTES {
                        s0 += *lutp.add(b * 256 + *wr.add(b) as usize);
                        s1 += *lutp.add((b + 1) * 256 + *wr.add(b + 1) as usize);
                        s2 += *lutp.add((b + 2) * 256 + *wr.add(b + 2) as usize);
                        s3 += *lutp.add((b + 3) * 256 + *wr.add(b + 3) as usize);
                        b += 4;
                    }
                    y[row] = (s0 + s1) + (s2 + s3);
                }
            }
        } else {
            build_ternary_lut(&x, &mut lut);
            let wtp = SyncPtr(wt.as_ptr() as *mut u8);
            let lutp = SyncPtr(lut.as_ptr() as *mut i32);
            let yp = SyncPtr(y.as_mut_ptr());
            dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                let r0 = R3_M * t / THREADS; let r1 = R3_M * (t + 1) / THREADS;
                for row in r0..r1 {
                    let wr = wtp.ptr().add(row * R3_BYTES);
                    let mut s0 = 0i32; let mut s1 = 0i32; let mut s2 = 0i32; let mut s3 = 0i32;
                    let mut b = 0usize;
                    while b < R3_BYTES {
                        s0 += *lutp.ptr().add(b * 256 + *wr.add(b) as usize);
                        s1 += *lutp.ptr().add((b + 1) * 256 + *wr.add(b + 1) as usize);
                        s2 += *lutp.ptr().add((b + 2) * 256 + *wr.add(b + 2) as usize);
                        s3 += *lutp.ptr().add((b + 3) * 256 + *wr.add(b + 3) as usize);
                        b += 4;
                    }
                    *yp.ptr().add(row) = (s0 + s1) + (s2 + s3);
                }
            });
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= warmup { times.push(dt); }
        if r + 1 == warmup + reps {
            let mut h = FNV_OFFSET;
            for &v in &y { h = fnv1a_u64(h, (v as u32) as u64); }
            chk = h;
        }
    }
    emit_result(mode, times, chk);
}

// ============================================================================
// R4: Bitwise Crypto Batch — ChaCha 2xQR + IEEE 802.3 CRC32 (2M blocks)
// ============================================================================
const R4_N: usize = 2_000_000;

fn make_crc32_table() -> [u32; 256] {
    let mut tbl = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 { c = if (c & 1) != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 }; }
        tbl[i as usize] = c;
    }
    tbl
}
#[inline(always)]
fn crc32_u32_lut(mut crc: u32, w: u32, tbl: &[u32; 256]) -> u32 {
    crc = (crc >> 8) ^ tbl[((crc ^ (w & 0xFF)) & 0xFF) as usize];
    crc = (crc >> 8) ^ tbl[((crc ^ ((w >> 8) & 0xFF)) & 0xFF) as usize];
    crc = (crc >> 8) ^ tbl[((crc ^ ((w >> 16) & 0xFF)) & 0xFF) as usize];
    crc = (crc >> 8) ^ tbl[((crc ^ ((w >> 24) & 0xFF)) & 0xFF) as usize];
    crc
}
#[inline(always)]
fn chacha_2qr(i: u32) -> (u32, u32, u32, u32) {
    let mut a = i.wrapping_mul(0x9E3779B1).wrapping_add(0x61707865);
    let mut b = i.wrapping_mul(0x85EBCA77).wrapping_add(0x3320646E);
    let mut c = i.wrapping_mul(0xC2B2AE3D).wrapping_add(0x79622D32);
    let mut d = i.wrapping_mul(0x27D4EB2F).wrapping_add(0x6B206574);
    for _ in 0..2 {
        a = a.wrapping_add(b); d ^= a; d = d.rotate_left(16);
        c = c.wrapping_add(d); b ^= c; b = b.rotate_left(12);
        a = a.wrapping_add(b); d ^= a; d = d.rotate_left(8);
        c = c.wrapping_add(d); b ^= c; b = b.rotate_left(7);
    }
    (a, b, c, d)
}

fn run_r4(reps: usize, warmup: usize, mode: &str) {
    let is_hw = matches!(mode, "r4_15c_hwcrc_gcd" | "r4_15c_hwcrc_pool");
    let sched = match mode {
        "r4_15c_lut_gcd" | "r4_15c_hwcrc_gcd" => Sched::Gcd,
        "r4_15c_lut_pool" | "r4_15c_hwcrc_pool" => Sched::Pool,
        _ => Sched::Single,
    };
    let tbl = make_crc32_table();
    let mut out = vec![0u32; R4_N];
    let q = if sched == Sched::Gcd { unsafe { dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) } } else { std::ptr::null_mut() };
    let pool = if sched == Sched::Pool { Some(PersistentPool::new()) } else { None };
    let mut times = Vec::with_capacity(reps);
    let mut chk = 0u64;

    for r in 0..(warmup + reps) {
        let t0 = Instant::now();
        if sched == Sched::Single {
            for i in 0..R4_N {
                let (a, b, c, d) = chacha_2qr(i as u32);
                let mut crc = 0xFFFF_FFFFu32;
                crc = crc32_u32_lut(crc, a, &tbl);
                crc = crc32_u32_lut(crc, b, &tbl);
                crc = crc32_u32_lut(crc, c, &tbl);
                crc = crc32_u32_lut(crc, d, &tbl);
                out[i] = crc ^ 0xFFFF_FFFF;
            }
        } else if !is_hw {
            let outp = SyncPtr(out.as_mut_ptr());
            dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                let i0 = R4_N * t / THREADS; let i1 = R4_N * (t + 1) / THREADS;
                for i in i0..i1 {
                    let (a, b, c, d) = chacha_2qr(i as u32);
                    let mut crc = 0xFFFF_FFFFu32;
                    crc = crc32_u32_lut(crc, a, &tbl);
                    crc = crc32_u32_lut(crc, b, &tbl);
                    crc = crc32_u32_lut(crc, c, &tbl);
                    crc = crc32_u32_lut(crc, d, &tbl);
                    *outp.ptr().add(i) = crc ^ 0xFFFF_FFFF;
                }
            });
        } else {
            let outp = SyncPtr(out.as_mut_ptr());
            dispatch_15c(sched, q, pool.as_ref(), |t| unsafe {
                let i0 = R4_N * t / THREADS; let i1 = R4_N * (t + 1) / THREADS;
                let ka = vdupq_n_u32(0x9E3779B1); let ca = vdupq_n_u32(0x61707865);
                let kb = vdupq_n_u32(0x85EBCA77); let cb = vdupq_n_u32(0x3320646E);
                let kc = vdupq_n_u32(0xC2B2AE3D); let cc = vdupq_n_u32(0x79622D32);
                let kd = vdupq_n_u32(0x27D4EB2F); let cd = vdupq_n_u32(0x6B206574);
                let mut i = i0;
                while i + 4 <= i1 {
                    let idx_arr = [i as u32, (i + 1) as u32, (i + 2) as u32, (i + 3) as u32];
                    let iv = vld1q_u32(idx_arr.as_ptr());
                    let mut a = vmlaq_u32(ca, iv, ka);
                    let mut b = vmlaq_u32(cb, iv, kb);
                    let mut c = vmlaq_u32(cc, iv, kc);
                    let mut d = vmlaq_u32(cd, iv, kd);
                    for _ in 0..2 {
                        a = vaddq_u32(a, b); d = veorq_u32(d, a); d = vorrq_u32(vshlq_n_u32::<16>(d), vshrq_n_u32::<16>(d));
                        c = vaddq_u32(c, d); b = veorq_u32(b, c); b = vorrq_u32(vshlq_n_u32::<12>(b), vshrq_n_u32::<20>(b));
                        a = vaddq_u32(a, b); d = veorq_u32(d, a); d = vorrq_u32(vshlq_n_u32::<8>(d), vshrq_n_u32::<24>(d));
                        c = vaddq_u32(c, d); b = veorq_u32(b, c); b = vorrq_u32(vshlq_n_u32::<7>(b), vshrq_n_u32::<25>(b));
                    }
                    let mut aa = [0u32; 4]; let mut ba = [0u32; 4]; let mut caa = [0u32; 4]; let mut da = [0u32; 4];
                    vst1q_u32(aa.as_mut_ptr(), a); vst1q_u32(ba.as_mut_ptr(), b);
                    vst1q_u32(caa.as_mut_ptr(), c); vst1q_u32(da.as_mut_ptr(), d);
                    for k in 0..4 {
                        let mut crc = 0xFFFF_FFFFu32;
                        crc = __crc32w(crc, aa[k]); crc = __crc32w(crc, ba[k]);
                        crc = __crc32w(crc, caa[k]); crc = __crc32w(crc, da[k]);
                        *outp.ptr().add(i + k) = crc ^ 0xFFFF_FFFF;
                    }
                    i += 4;
                }
                while i < i1 {
                    let (a, b, c, d) = chacha_2qr(i as u32);
                    let mut crc = 0xFFFF_FFFFu32;
                    crc = __crc32w(crc, a); crc = __crc32w(crc, b);
                    crc = __crc32w(crc, c); crc = __crc32w(crc, d);
                    *outp.ptr().add(i) = crc ^ 0xFFFF_FFFF;
                    i += 1;
                }
            });
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        if r >= warmup { times.push(dt); }
        if r + 1 == warmup + reps {
            let mut h = FNV_OFFSET;
            for &v in &out { h = fnv1a_u64(h, v as u64); }
            chk = h;
        }
    }
    emit_result(mode, times, chk);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 { eprintln!("Usage: rosetta_rust <bench> [reps] [warmup]"); std::process::exit(1); }
    let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(7);
    let warmup: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    match args[1].as_str() {
        "r1_oop_1t" => run_r1_oop_1t(reps, warmup),
        "r1_soa_1t" => run_r1_soa(reps, warmup, Sched::Single, "r1_soa_1t"),
        "r1_soa_15c_gcd" => run_r1_soa(reps, warmup, Sched::Gcd, "r1_soa_15c_gcd"),
        "r1_soa_15c_pool" => run_r1_soa(reps, warmup, Sched::Pool, "r1_soa_15c_pool"),
        "r2_1t" => run_r2(reps, warmup, Sched::Single, "r2_1t"),
        "r2_15c_gcd" => run_r2(reps, warmup, Sched::Gcd, "r2_15c_gcd"),
        "r2_15c_pool" => run_r2(reps, warmup, Sched::Pool, "r2_15c_pool"),
        "r3_dense_1t" => run_r3_dense(reps, warmup, Sched::Single, "r3_dense_1t"),
        "r3_dense_15c_neon_gcd" => run_r3_dense(reps, warmup, Sched::Gcd, "r3_dense_15c_neon_gcd"),
        "r3_dense_15c_neon_pool" => run_r3_dense(reps, warmup, Sched::Pool, "r3_dense_15c_neon_pool"),
        "r3_ternary_1t" => run_r3_ternary(reps, warmup, "r3_ternary_1t"),
        "r3_ternary_15c_gcd" => run_r3_ternary(reps, warmup, "r3_ternary_15c_gcd"),
        "r3_ternary_15c_pool" => run_r3_ternary(reps, warmup, "r3_ternary_15c_pool"),
        "r3_ternary_15c_sdot_gcd" => run_r3_ternary(reps, warmup, "r3_ternary_15c_sdot_gcd"),
        "r3_ternary_15c_sdot_pool" => run_r3_ternary(reps, warmup, "r3_ternary_15c_sdot_pool"),
        "r4_1t_lut" => run_r4(reps, warmup, "r4_1t_lut"),
        "r4_15c_lut_gcd" => run_r4(reps, warmup, "r4_15c_lut_gcd"),
        "r4_15c_lut_pool" => run_r4(reps, warmup, "r4_15c_lut_pool"),
        "r4_15c_hwcrc_gcd" => run_r4(reps, warmup, "r4_15c_hwcrc_gcd"),
        "r4_15c_hwcrc_pool" => run_r4(reps, warmup, "r4_15c_hwcrc_pool"),
        other => { eprintln!("Unknown bench: {}", other); std::process::exit(1); }
    }
}
