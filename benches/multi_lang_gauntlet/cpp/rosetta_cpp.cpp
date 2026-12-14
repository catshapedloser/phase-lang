// Wave 9 Track 9A — Zero-Defect Symmetric 6-Language Rosetta Suite (C++20 Reference)
// Location: benches/multi_lang_gauntlet/cpp/
// Build: clang++ -std=c++20 -O3 -mcpu=native -ffp-contract=off -fno-fast-math \
//        -DACCELERATE_NEW_LAPACK -Wall -Wextra -Werror -framework Accelerate \
//        rosetta_cpp.cpp -o rosetta_cpp
#include <Accelerate/Accelerate.h>
#include <arm_acle.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static constexpr size_t kThreads = 15;
static constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
static constexpr uint64_t kFnvPrime  = 0x00000100000001b3ULL;

enum class Sched { Single, Gcd, Pool };

static inline uint64_t fnv1a_u64(uint64_t h, uint64_t x) {
    return (h ^ x) * kFnvPrime;
}
static inline uint64_t f64_bits_norm(double v) {
    if (v == 0.0) return 0ULL;
    uint64_t b = 0;
    std::memcpy(&b, &v, 8);
    return b;
}
static inline uint32_t f32_bits_norm(float v) {
    if (v == 0.0f) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return b;
}
static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}
static void emit_result(const char *variant, std::vector<double> &times, uint64_t chk) {
    std::sort(times.begin(), times.end());
    double med = times[times.size() / 2];
    double mn  = times.front();
    double mx  = times.back();
    std::printf("RESULT %s %.4f %.4f %.4f 0x%016llx %zu\n",
                variant, med, mn, mx, (unsigned long long)chk, times.size());
}

// 64-byte aligned RAII buffer for optimal NEON / Apple Accelerate cblas alignment
template <typename T>
struct AlignedBuf {
    T *ptr = nullptr;
    size_t len = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) : len(n) {
        if (n > 0) {
            size_t bytes = n * sizeof(T);
            if (posix_memalign(reinterpret_cast<void **>(&ptr), 64, bytes) != 0) {
                std::abort();
            }
            std::memset(ptr, 0, bytes);
        }
    }
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    T *data() { return ptr; }
    const T *data() const { return ptr; }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

// Persistent 15-thread hybrid atomic-spin + condvar pool (100% symmetric with Rust PersistentPool)
class PersistentPool {
    using InvokeFn = void (*)(void *, size_t);
    std::atomic<void *> func_{nullptr};
    std::atomic<InvokeFn> invoke_{nullptr};
    std::atomic<size_t> gen_fast_{0};
    std::atomic<size_t> waiters_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<size_t> done_{0};
    std::atomic<bool> stop_{false};
    std::vector<std::thread> workers_;

public:
    PersistentPool() {
        workers_.reserve(kThreads - 1);
        for (size_t tid = 1; tid < kThreads; ++tid) {
            workers_.emplace_back([this, tid]() {
                size_t my_gen = 0;
                for (;;) {
                    uint32_t spins = 0;
                    size_t cur = gen_fast_.load(std::memory_order_acquire);
                    while (cur == my_gen) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        if (spins < 8000u) {
                            __builtin_arm_yield();
                            ++spins;
                            cur = gen_fast_.load(std::memory_order_acquire);
                        } else {
                            std::unique_lock<std::mutex> lk(mu_);
                            waiters_.fetch_add(1, std::memory_order_seq_cst);
                            cur = gen_fast_.load(std::memory_order_seq_cst);
                            while (cur == my_gen && !stop_.load(std::memory_order_acquire)) {
                                cv_.wait(lk);
                                cur = gen_fast_.load(std::memory_order_seq_cst);
                            }
                            waiters_.fetch_sub(1, std::memory_order_relaxed);
                        }
                    }
                    if (stop_.load(std::memory_order_acquire)) return;
                    my_gen = cur;
                    InvokeFn inv = invoke_.load(std::memory_order_acquire);
                    void *fptr = func_.load(std::memory_order_acquire);
                    inv(fptr, tid);
                    done_.fetch_add(1, std::memory_order_acq_rel);
                }
            });
        }
    }

    ~PersistentPool() {
        stop_.store(true, std::memory_order_seq_cst);
        gen_fast_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        for (auto &w : workers_) w.join();
    }

    PersistentPool(const PersistentPool &) = delete;
    PersistentPool &operator=(const PersistentPool &) = delete;

    template <typename F>
    void parallel_for(F &&f) {
        auto tramp = [](void *p, size_t tid) { (*static_cast<F *>(p))(tid); };
        func_.store(static_cast<void *>(&f), std::memory_order_release);
        invoke_.store(tramp, std::memory_order_release);
        done_.store(0, std::memory_order_release);
        size_t next = gen_fast_.load(std::memory_order_relaxed) + 1;
        gen_fast_.store(next, std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        f(0);
        while (done_.load(std::memory_order_acquire) < kThreads - 1) {
            __builtin_arm_yield();
        }
    }
};

template <typename F>
static inline void dispatch_15c(Sched sched, dispatch_queue_t q, PersistentPool *pool, F &&f) {
    if (sched == Sched::Pool) {
        pool->parallel_for(std::forward<F>(f));
    } else {
        auto *fp = &f;
        dispatch_apply(kThreads, q, ^(size_t t) { (*fp)(t); });
    }
}

// ============================================================================
// R1: 100K-Entity Spatial Physics Swarm Tick (10 ticks)
//   Variants: r1_oop_1t, r1_soa_1t, r1_soa_15c_gcd, r1_soa_15c_pool
// ============================================================================
static constexpr size_t kR1N = 100000;
static constexpr int    kR1Ticks = 10;
static constexpr size_t kR1Cells = 4096;

struct EntityAoS {
    double px, py, pz;
    double vx, vy, vz;
    double mass, hp;
    uint32_t flags, cell;
};

static void init_r1_aos(std::vector<EntityAoS> &e) {
    e.resize(kR1N);
    for (size_t i = 0; i < kR1N; ++i) {
        uint32_t h0 = mix32((uint32_t)i + 1u);
        uint32_t h1 = mix32((uint32_t)i + 100001u);
        uint32_t h2 = mix32((uint32_t)i + 200001u);
        uint32_t h3 = mix32((uint32_t)i + 300001u);
        e[i].px = (double)(h0 & 1023u) + (double)((h0 >> 10) & 15u) * 0.0625;
        e[i].py = (double)((h0 >> 14) & 1023u) + (double)((h0 >> 24) & 15u) * 0.0625;
        e[i].pz = (double)(h1 & 255u) + (double)((h1 >> 8) & 15u) * 0.0625;
        e[i].vx = ((double)(h2 & 63u) - 32.0) * 0.25;
        e[i].vy = ((double)((h2 >> 6) & 63u) - 32.0) * 0.25;
        e[i].vz = ((double)((h2 >> 12) & 31u) - 16.0) * 0.25;
        e[i].mass = 1.0 + (double)(h3 & 7u) * 0.25;
        e[i].hp = 100.0;
        e[i].flags = h3 & 255u;
        e[i].cell = 0u;
    }
}

static uint64_t hash_r1_aos(const std::vector<EntityAoS> &e, const uint32_t *grid) {
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < kR1N; ++i) {
        h = fnv1a_u64(h, f64_bits_norm(e[i].px));
        h = fnv1a_u64(h, f64_bits_norm(e[i].py));
        h = fnv1a_u64(h, f64_bits_norm(e[i].pz));
        h = fnv1a_u64(h, f64_bits_norm(e[i].vx));
        h = fnv1a_u64(h, f64_bits_norm(e[i].vy));
        h = fnv1a_u64(h, f64_bits_norm(e[i].vz));
    }
    for (size_t c = 0; c < kR1Cells; ++c) h = fnv1a_u64(h, (uint64_t)grid[c]);
    return h;
}

static void run_r1_oop_1t(int reps, int warmup) {
    constexpr double DT = 0.015625, DRAG = 0.9921875, VORTEX = 0.03125;
    constexpr double REPULSE = 0.0001220703125, GRAV = -0.125, RESTORE_Z = 0.015625;
    std::vector<EntityAoS> init_e, e;
    init_r1_aos(init_e);
    e.resize(kR1N);
    uint32_t grid[kR1Cells];
    std::vector<double> times;
    times.reserve((size_t)reps);
    uint64_t chk = 0;

    for (int r = -warmup; r < reps; ++r) {
        std::memcpy(e.data(), init_e.data(), kR1N * sizeof(EntityAoS));
        double t0 = now_ms();
        for (int tick = 0; tick < kR1Ticks; ++tick) {
            std::memset(grid, 0, sizeof(grid));
            for (size_t i = 0; i < kR1N; ++i) {
                uint32_t cx = (uint32_t)(int)(e[i].px * 0.0625) & 63u;
                uint32_t cy = (uint32_t)(int)(e[i].py * 0.0625) & 63u;
                uint32_t c = (cy << 6) | cx;
                e[i].cell = c;
                grid[c] += 1u;
            }
            for (size_t i = 0; i < kR1N; ++i) {
                double density = (double)grid[e[i].cell];
                double dx = e[i].px - 512.0;
                double dy = e[i].py - 512.0;
                double ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
                double ay = (dx * VORTEX) + ((dy * density) * REPULSE);
                double az = GRAV - (e[i].pz * RESTORE_Z);
                double nvx = (e[i].vx + (ax * DT)) * DRAG;
                double nvy = (e[i].vy + (ay * DT)) * DRAG;
                double nvz = (e[i].vz + (az * DT)) * DRAG;
                double npx = e[i].px + (nvx * DT);
                double npy = e[i].py + (nvy * DT);
                double npz = e[i].pz + (nvz * DT);
                if (npx < 0.0) { npx = -npx; nvx = -nvx * 0.5; }
                else if (npx >= 1024.0) { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
                if (npy < 0.0) { npy = -npy; nvy = -nvy * 0.5; }
                else if (npy >= 1024.0) { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
                if (npz < 0.0) { npz = -npz; nvz = -nvz * 0.5; }
                else if (npz >= 256.0) { npz = 512.0 - npz; nvz = -nvz * 0.5; }
                e[i].px = npx; e[i].py = npy; e[i].pz = npz;
                e[i].vx = nvx; e[i].vy = nvy; e[i].vz = nvz;
            }
        }
        double t1 = now_ms();
        if (r >= 0) times.push_back(t1 - t0);
        if (r == reps - 1) chk = hash_r1_aos(e, grid);
    }
    emit_result("r1_oop_1t", times, chk);
}

static void run_r1_soa(int reps, int warmup, Sched sched, const char *variant) {
    constexpr double DT = 0.015625, DRAG = 0.9921875, VORTEX = 0.03125;
    constexpr double REPULSE = 0.0001220703125, GRAV = -0.125, RESTORE_Z = 0.015625;
    std::vector<double> ipx(kR1N), ipy(kR1N), ipz(kR1N), ivx(kR1N), ivy(kR1N), ivz(kR1N);
    for (size_t i = 0; i < kR1N; ++i) {
        uint32_t h0 = mix32((uint32_t)i + 1u);
        uint32_t h1 = mix32((uint32_t)i + 100001u);
        uint32_t h2 = mix32((uint32_t)i + 200001u);
        ipx[i] = (double)(h0 & 1023u) + (double)((h0 >> 10) & 15u) * 0.0625;
        ipy[i] = (double)((h0 >> 14) & 1023u) + (double)((h0 >> 24) & 15u) * 0.0625;
        ipz[i] = (double)(h1 & 255u) + (double)((h1 >> 8) & 15u) * 0.0625;
        ivx[i] = ((double)(h2 & 63u) - 32.0) * 0.25;
        ivy[i] = ((double)((h2 >> 6) & 63u) - 32.0) * 0.25;
        ivz[i] = ((double)((h2 >> 12) & 31u) - 16.0) * 0.25;
    }
    std::vector<double> spx(kR1N), spy(kR1N), spz(kR1N), svx(kR1N), svy(kR1N), svz(kR1N);
    std::vector<uint32_t> scell(kR1N, 0u);
    uint32_t grid[kR1Cells];
    std::vector<uint32_t> tgrid(sched == Sched::Single ? 0 : kThreads * kR1Cells, 0u);
    dispatch_queue_t q = (sched == Sched::Gcd) ? dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) : nullptr;
    std::unique_ptr<PersistentPool> pool;
    if (sched == Sched::Pool) pool = std::make_unique<PersistentPool>();
    std::vector<double> times;
    times.reserve((size_t)reps);
    uint64_t chk = 0;

    for (int r = -warmup; r < reps; ++r) {
        std::memcpy(spx.data(), ipx.data(), kR1N * sizeof(double));
        std::memcpy(spy.data(), ipy.data(), kR1N * sizeof(double));
        std::memcpy(spz.data(), ipz.data(), kR1N * sizeof(double));
        std::memcpy(svx.data(), ivx.data(), kR1N * sizeof(double));
        std::memcpy(svy.data(), ivy.data(), kR1N * sizeof(double));
        std::memcpy(svz.data(), ivz.data(), kR1N * sizeof(double));
        double *__restrict px = spx.data(), *__restrict py = spy.data(), *__restrict pz = spz.data();
        double *__restrict vx = svx.data(), *__restrict vy = svy.data(), *__restrict vz = svz.data();
        uint32_t *__restrict cell = scell.data();
        uint32_t *tgrid_p = tgrid.data();
        uint32_t *grid_p = grid;

        double t0 = now_ms();
        for (int tick = 0; tick < kR1Ticks; ++tick) {
            if (sched == Sched::Single) {
                std::memset(grid_p, 0, kR1Cells * sizeof(uint32_t));
                for (size_t i = 0; i < kR1N; ++i) {
                    uint32_t cx = (uint32_t)(int)(px[i] * 0.0625) & 63u;
                    uint32_t cy = (uint32_t)(int)(py[i] * 0.0625) & 63u;
                    uint32_t c = (cy << 6) | cx;
                    cell[i] = c;
                    grid_p[c] += 1u;
                }
                for (size_t i = 0; i < kR1N; ++i) {
                    double density = (double)grid_p[cell[i]];
                    double dx = px[i] - 512.0;
                    double dy = py[i] - 512.0;
                    double ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
                    double ay = (dx * VORTEX) + ((dy * density) * REPULSE);
                    double az = GRAV - (pz[i] * RESTORE_Z);
                    double nvx = (vx[i] + (ax * DT)) * DRAG;
                    double nvy = (vy[i] + (ay * DT)) * DRAG;
                    double nvz = (vz[i] + (az * DT)) * DRAG;
                    double npx = px[i] + (nvx * DT);
                    double npy = py[i] + (nvy * DT);
                    double npz = pz[i] + (nvz * DT);
                    if (npx < 0.0) { npx = -npx; nvx = -nvx * 0.5; }
                    else if (npx >= 1024.0) { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
                    if (npy < 0.0) { npy = -npy; nvy = -nvy * 0.5; }
                    else if (npy >= 1024.0) { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
                    if (npz < 0.0) { npz = -npz; nvz = -nvz * 0.5; }
                    else if (npz >= 256.0) { npz = 512.0 - npz; nvz = -nvz * 0.5; }
                    px[i] = npx; py[i] = npy; pz[i] = npz;
                    vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
                }
            } else {
                dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                    size_t i0 = kR1N * t / kThreads, i1 = kR1N * (t + 1) / kThreads;
                    uint32_t *lg = tgrid_p + t * kR1Cells;
                    std::memset(lg, 0, kR1Cells * sizeof(uint32_t));
                    for (size_t i = i0; i < i1; ++i) {
                        uint32_t cx = (uint32_t)(int)(px[i] * 0.0625) & 63u;
                        uint32_t cy = (uint32_t)(int)(py[i] * 0.0625) & 63u;
                        uint32_t c = (cy << 6) | cx;
                        cell[i] = c;
                        lg[c] += 1u;
                    }
                });
                for (size_t c = 0; c < kR1Cells; ++c) {
                    uint32_t sum = 0;
                    for (size_t t = 0; t < kThreads; ++t) sum += tgrid_p[t * kR1Cells + c];
                    grid_p[c] = sum;
                }
                dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                    size_t i0 = kR1N * t / kThreads, i1 = kR1N * (t + 1) / kThreads;
                    for (size_t i = i0; i < i1; ++i) {
                        double density = (double)grid_p[cell[i]];
                        double dx = px[i] - 512.0;
                        double dy = py[i] - 512.0;
                        double ax = ((-dy) * VORTEX) + ((dx * density) * REPULSE);
                        double ay = (dx * VORTEX) + ((dy * density) * REPULSE);
                        double az = GRAV - (pz[i] * RESTORE_Z);
                        double nvx = (vx[i] + (ax * DT)) * DRAG;
                        double nvy = (vy[i] + (ay * DT)) * DRAG;
                        double nvz = (vz[i] + (az * DT)) * DRAG;
                        double npx = px[i] + (nvx * DT);
                        double npy = py[i] + (nvy * DT);
                        double npz = pz[i] + (nvz * DT);
                        if (npx < 0.0) { npx = -npx; nvx = -nvx * 0.5; }
                        else if (npx >= 1024.0) { npx = 2048.0 - npx; nvx = -nvx * 0.5; }
                        if (npy < 0.0) { npy = -npy; nvy = -nvy * 0.5; }
                        else if (npy >= 1024.0) { npy = 2048.0 - npy; nvy = -nvy * 0.5; }
                        if (npz < 0.0) { npz = -npz; nvz = -nvz * 0.5; }
                        else if (npz >= 256.0) { npz = 512.0 - npz; nvz = -nvz * 0.5; }
                        px[i] = npx; py[i] = npy; pz[i] = npz;
                        vx[i] = nvx; vy[i] = nvy; vz[i] = nvz;
                    }
                });
            }
        }
        double t1 = now_ms();
        if (r >= 0) times.push_back(t1 - t0);
        if (r == reps - 1) {
            uint64_t h = kFnvOffset;
            for (size_t i = 0; i < kR1N; ++i) {
                h = fnv1a_u64(h, f64_bits_norm(spx[i]));
                h = fnv1a_u64(h, f64_bits_norm(spy[i]));
                h = fnv1a_u64(h, f64_bits_norm(spz[i]));
                h = fnv1a_u64(h, f64_bits_norm(svx[i]));
                h = fnv1a_u64(h, f64_bits_norm(svy[i]));
                h = fnv1a_u64(h, f64_bits_norm(svz[i]));
            }
            for (size_t c = 0; c < kR1Cells; ++c) h = fnv1a_u64(h, (uint64_t)grid_p[c]);
            chk = h;
        }
    }
    emit_result(variant, times, chk);
}

// ============================================================================
// R2: 4K (4096x4096) 3x3 Stencil Filter + 256-Bin Histogram Analytics
//   Variants: r2_1t, r2_15c_gcd, r2_15c_pool, r2_15c_neon_gcd, r2_15c_neon
// ============================================================================
static constexpr size_t kR2W = 4096, kR2H = 4096, kR2N = kR2W * kR2H;

static void stencil_rows_scalar(const uint8_t *__restrict img, uint8_t *__restrict out,
                                uint32_t *__restrict hist, size_t y0, size_t y1) {
    std::memset(hist, 0, 256 * sizeof(uint32_t));
    for (size_t y = y0; y < y1; ++y) {
        const size_t row = y * kR2W;
        if (y == 0 || y == kR2H - 1) {
            std::memcpy(out + row, img + row, kR2W);
            for (size_t x = 0; x < kR2W; ++x) hist[out[row + x]] += 1u;
            continue;
        }
        out[row] = img[row];
        hist[out[row]] += 1u;
        const uint8_t *__restrict r0 = img + row - kR2W;
        const uint8_t *__restrict r1 = img + row;
        const uint8_t *__restrict r2 = img + row + kR2W;
        uint8_t *__restrict dst = out + row;
        for (size_t x = 1; x < kR2W - 1; ++x) {
            int p00 = r0[x - 1], p01 = r0[x], p02 = r0[x + 1];
            int p10 = r1[x - 1], p11 = r1[x], p12 = r1[x + 1];
            int p20 = r2[x - 1], p21 = r2[x], p22 = r2[x + 1];
            int blur = (p00 + (p01 << 1) + p02 + (p10 << 1) + (p11 << 2) + (p12 << 1) + p20 + (p21 << 1) + p22) >> 4;
            int gx = (p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20);
            int gy = (p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02);
            int edge = ((gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy)) >> 3;
            int v = blur + edge;
            uint8_t px = (uint8_t)(v > 255 ? 255 : v);
            dst[x] = px;
            hist[px] += 1u;
        }
        out[row + kR2W - 1] = img[row + kR2W - 1];
        hist[out[row + kR2W - 1]] += 1u;
    }
}

static inline uint8x8_t stencil_8px_neon(
    uint8x8_t p00, uint8x8_t p01, uint8x8_t p02,
    uint8x8_t p10, uint8x8_t p11, uint8x8_t p12,
    uint8x8_t p20, uint8x8_t p21, uint8x8_t p22) {
    uint16x8_t c_sum = vaddq_u16(vaddl_u8(p00, p02), vaddl_u8(p20, p22));
    uint16x8_t e_sum = vaddq_u16(vaddl_u8(p01, p21), vaddl_u8(p10, p12));
    uint16x8_t mid   = vshlq_n_u16(vmovl_u8(p11), 2);
    uint16x8_t blur  = vshrq_n_u16(vaddq_u16(vaddq_u16(c_sum, vshlq_n_u16(e_sum, 1)), mid), 4);

    uint16x8_t r_col = vaddq_u16(vaddl_u8(p02, p22), vshlq_n_u16(vmovl_u8(p12), 1));
    uint16x8_t l_col = vaddq_u16(vaddl_u8(p00, p20), vshlq_n_u16(vmovl_u8(p10), 1));
    uint16x8_t agx   = vabdq_u16(r_col, l_col);

    uint16x8_t b_row = vaddq_u16(vaddl_u8(p20, p22), vshlq_n_u16(vmovl_u8(p21), 1));
    uint16x8_t t_row = vaddq_u16(vaddl_u8(p00, p02), vshlq_n_u16(vmovl_u8(p01), 1));
    uint16x8_t agy   = vabdq_u16(b_row, t_row);

    uint16x8_t edge  = vshrq_n_u16(vaddq_u16(agx, agy), 3);
    return vqmovn_u16(vaddq_u16(blur, edge));
}

static void stencil_rows_neon(const uint8_t *__restrict img, uint8_t *__restrict out,
                              uint32_t *__restrict hist, size_t y0, size_t y1) {
    uint32_t h0[256] = {}, h1[256] = {}, h2[256] = {}, h3[256] = {};
    for (size_t y = y0; y < y1; ++y) {
        const size_t row = y * kR2W;
        if (y == 0 || y == kR2H - 1) {
            std::memcpy(out + row, img + row, kR2W);
            for (size_t x = 0; x < kR2W; x += 4) {
                h0[out[row + x + 0]] += 1u;
                h1[out[row + x + 1]] += 1u;
                h2[out[row + x + 2]] += 1u;
                h3[out[row + x + 3]] += 1u;
            }
            continue;
        }
        out[row] = img[row];
        h0[out[row]] += 1u;
        const uint8_t *__restrict r0 = img + row - kR2W;
        const uint8_t *__restrict r1 = img + row;
        const uint8_t *__restrict r2 = img + row + kR2W;
        uint8_t *__restrict dst = out + row;
        size_t x = 1;
        for (; x + 16 <= kR2W - 1; x += 16) {
            uint8x16_t v00 = vld1q_u8(r0 + x - 1), v01 = vld1q_u8(r0 + x), v02 = vld1q_u8(r0 + x + 1);
            uint8x16_t v10 = vld1q_u8(r1 + x - 1), v11 = vld1q_u8(r1 + x), v12 = vld1q_u8(r1 + x + 1);
            uint8x16_t v20 = vld1q_u8(r2 + x - 1), v21 = vld1q_u8(r2 + x), v22 = vld1q_u8(r2 + x + 1);
            uint8x8_t lo = stencil_8px_neon(
                vget_low_u8(v00), vget_low_u8(v01), vget_low_u8(v02),
                vget_low_u8(v10), vget_low_u8(v11), vget_low_u8(v12),
                vget_low_u8(v20), vget_low_u8(v21), vget_low_u8(v22));
            uint8x8_t hi = stencil_8px_neon(
                vget_high_u8(v00), vget_high_u8(v01), vget_high_u8(v02),
                vget_high_u8(v10), vget_high_u8(v11), vget_high_u8(v12),
                vget_high_u8(v20), vget_high_u8(v21), vget_high_u8(v22));
            uint8x16_t res = vcombine_u8(lo, hi);
            vst1q_u8(dst + x, res);
            alignas(16) uint8_t tmp[16];
            vst1q_u8(tmp, res);
            for (int k = 0; k < 16; k += 4) {
                h0[tmp[k + 0]] += 1u;
                h1[tmp[k + 1]] += 1u;
                h2[tmp[k + 2]] += 1u;
                h3[tmp[k + 3]] += 1u;
            }
        }
        for (; x < kR2W - 1; ++x) {
            int p00 = r0[x - 1], p01 = r0[x], p02 = r0[x + 1];
            int p10 = r1[x - 1], p11 = r1[x], p12 = r1[x + 1];
            int p20 = r2[x - 1], p21 = r2[x], p22 = r2[x + 1];
            int blur = (p00 + (p01 << 1) + p02 + (p10 << 1) + (p11 << 2) + (p12 << 1) + p20 + (p21 << 1) + p22) >> 4;
            int gx = (p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20);
            int gy = (p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02);
            int edge = ((gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy)) >> 3;
            int v = blur + edge;
            uint8_t px = (uint8_t)(v > 255 ? 255 : v);
            dst[x] = px;
            h0[px] += 1u;
        }
        out[row + kR2W - 1] = img[row + kR2W - 1];
        h0[out[row + kR2W - 1]] += 1u;
    }
    for (size_t b = 0; b < 256; ++b) {
        hist[b] = h0[b] + h1[b] + h2[b] + h3[b];
    }
}

static void run_r2(int reps, int warmup, Sched sched, bool use_neon, const char *variant) {
    std::vector<uint8_t> img(kR2N), out(kR2N);
    for (size_t i = 0; i < kR2N; ++i) img[i] = (uint8_t)((mix32((uint32_t)i + 0x12345u) >> 16) & 255u);
    uint32_t hist[256];
    std::vector<uint32_t> thist(sched == Sched::Single ? 0 : kThreads * 256, 0u);
    dispatch_queue_t q = (sched == Sched::Gcd) ? dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) : nullptr;
    std::unique_ptr<PersistentPool> pool;
    if (sched == Sched::Pool) pool = std::make_unique<PersistentPool>();
    std::vector<double> times;
    times.reserve((size_t)reps);
    uint64_t chk = 0;

    for (int r = -warmup; r < reps; ++r) {
        const uint8_t *img_p = img.data();
        uint8_t *out_p = out.data();
        uint32_t *th_p = thist.data();
        double t0 = now_ms();
        if (sched == Sched::Single) {
            if (use_neon) stencil_rows_neon(img_p, out_p, hist, 0, kR2H);
            else stencil_rows_scalar(img_p, out_p, hist, 0, kR2H);
        } else {
            dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                size_t y0 = kR2H * t / kThreads, y1 = kR2H * (t + 1) / kThreads;
                if (use_neon) stencil_rows_neon(img_p, out_p, th_p + t * 256, y0, y1);
                else stencil_rows_scalar(img_p, out_p, th_p + t * 256, y0, y1);
            });
            for (size_t b = 0; b < 256; ++b) {
                uint32_t s = 0;
                for (size_t t = 0; t < kThreads; ++t) s += th_p[t * 256 + b];
                hist[b] = s;
            }
        }
        uint64_t total_sum = 0, bright = 0, cum = 0, median_bin = 255;
        bool found = false;
        for (size_t b = 0; b < 256; ++b) {
            uint64_t cnt = hist[b];
            total_sum += b * cnt;
            if (b >= 200) bright += cnt;
            cum += cnt;
            if (!found && cum >= (kR2N / 2)) { median_bin = b; found = true; }
        }
        double t1 = now_ms();
        if (r >= 0) times.push_back(t1 - t0);
        if (r == reps - 1) {
            uint64_t h = kFnvOffset;
            for (size_t b = 0; b < 256; ++b) h = fnv1a_u64(h, (uint64_t)hist[b]);
            h = fnv1a_u64(h, total_sum);
            h = fnv1a_u64(h, bright);
            h = fnv1a_u64(h, median_bin);
            for (size_t i = 0; i < kR2N; i += 1021) h = fnv1a_u64(h, (uint64_t)out[i]);
            chk = h;
        }
    }
    emit_result(variant, times, chk);
}

// ============================================================================
// R3a: ML Dense f32 GEMV (4096x4096, 64 MiB W * x -> y)
//   Variants: r3_dense_1t, r3_dense_15c_neon_gcd, r3_dense_15c_neon_pool, r3_dense_accel
// ============================================================================
static constexpr size_t kR3M = 4096, kR3K = 4096;

static void run_r3_dense(int reps, int warmup, const char *mode) {
    AlignedBuf<float> W(kR3M * kR3K), x(kR3K), y(kR3M);
    for (size_t i = 0; i < kR3M * kR3K; ++i)
        W[i] = (float)((int)((mix32((uint32_t)i + 7u) >> 20) & 7u) - 3) * 0.25f;
    for (size_t c = 0; c < kR3K; ++c)
        x[c] = (float)((int)((mix32((uint32_t)c + 99991u) >> 20) & 7u) - 3) * 0.5f;

    Sched sched = Sched::Single;
    bool is_accel = (std::strcmp(mode, "r3_dense_accel") == 0);
    if (std::strcmp(mode, "r3_dense_15c_neon_gcd") == 0) sched = Sched::Gcd;
    else if (std::strcmp(mode, "r3_dense_15c_neon_pool") == 0) sched = Sched::Pool;

    dispatch_queue_t q = (sched == Sched::Gcd) ? dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) : nullptr;
    std::unique_ptr<PersistentPool> pool;
    if (sched == Sched::Pool) pool = std::make_unique<PersistentPool>();
    std::vector<double> times;
    times.reserve((size_t)reps);
    uint64_t chk = 0;
    const float *Wp = W.data(), *xp = x.data();
    float *yp = y.data();

    for (int r = -warmup; r < reps; ++r) {
        double t0 = now_ms();
        if (is_accel) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)kR3M, (int)kR3K,
                        1.0f, Wp, (int)kR3K, xp, 1, 0.0f, yp, 1);
        } else if (sched == Sched::Single) {
            for (size_t row = 0; row < kR3M; ++row) {
                const float *wr = Wp + row * kR3K;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (size_t c = 0; c < kR3K; c += 16) {
                    a0 = vfmaq_f32(a0, vld1q_f32(wr + c),      vld1q_f32(xp + c));
                    a1 = vfmaq_f32(a1, vld1q_f32(wr + c + 4),  vld1q_f32(xp + c + 4));
                    a2 = vfmaq_f32(a2, vld1q_f32(wr + c + 8),  vld1q_f32(xp + c + 8));
                    a3 = vfmaq_f32(a3, vld1q_f32(wr + c + 12), vld1q_f32(xp + c + 12));
                }
                yp[row] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
            }
        } else {
            dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                size_t r0 = kR3M * t / kThreads, r1 = kR3M * (t + 1) / kThreads;
                for (size_t row = r0; row < r1; ++row) {
                    const float *wr = Wp + row * kR3K;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    for (size_t c = 0; c < kR3K; c += 16) {
                        a0 = vfmaq_f32(a0, vld1q_f32(wr + c),      vld1q_f32(xp + c));
                        a1 = vfmaq_f32(a1, vld1q_f32(wr + c + 4),  vld1q_f32(xp + c + 4));
                        a2 = vfmaq_f32(a2, vld1q_f32(wr + c + 8),  vld1q_f32(xp + c + 8));
                        a3 = vfmaq_f32(a3, vld1q_f32(wr + c + 12), vld1q_f32(xp + c + 12));
                    }
                    yp[row] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                }
            });
        }
        double t1 = now_ms();
        if (r >= 0) times.push_back(t1 - t0);
        if (r == reps - 1) {
            uint64_t h = kFnvOffset;
            for (size_t row = 0; row < kR3M; ++row) h = fnv1a_u64(h, (uint64_t)f32_bits_norm(yp[row]));
            chk = h;
        }
    }
    emit_result(mode, times, chk);
}

// ============================================================================
// R3b: ML Quantized 2-Bit Packed Ternary GEMV (4 MiB packed W_tern * x_i32)
//   Only allocates `lut` (1 MiB) for LUT modes; only allocates `x0..x3` for SDOT!
// ============================================================================
static constexpr size_t kR3Bytes = kR3K / 4;

static inline void build_ternary_lut(const int32_t *__restrict x, int32_t *__restrict lut) {
    static constexpr int32_t dec[4] = { 0, 1, -1, 0 };
    for (size_t b = 0; b < kR3Bytes; ++b) {
        int32_t x0 = x[b * 4 + 0], x1 = x[b * 4 + 1], x2 = x[b * 4 + 2], x3 = x[b * 4 + 3];
        int32_t *dst = lut + b * 256;
        for (int code = 0; code < 256; ++code) {
            dst[code] = dec[code & 3] * x0
                      + dec[(code >> 2) & 3] * x1
                      + dec[(code >> 4) & 3] * x2
                      + dec[(code >> 6) & 3] * x3;
        }
    }
}

static void run_r3_ternary(int reps, int warmup, const char *mode) {
    bool is_sdot = (std::strcmp(mode, "r3_ternary_15c_sdot_gcd") == 0
                 || std::strcmp(mode, "r3_ternary_15c_sdot_pool") == 0);
    Sched sched = Sched::Single;
    if (std::strcmp(mode, "r3_ternary_15c_gcd") == 0 || std::strcmp(mode, "r3_ternary_15c_sdot_gcd") == 0)
        sched = Sched::Gcd;
    else if (std::strcmp(mode, "r3_ternary_15c_pool") == 0 || std::strcmp(mode, "r3_ternary_15c_sdot_pool") == 0)
        sched = Sched::Pool;

    std::vector<uint8_t> Wt(kR3M * kR3Bytes);
    std::vector<int32_t> x(kR3K), y(kR3M, 0);
    std::vector<int32_t> lut(is_sdot ? 0 : kR3Bytes * 256);
    std::vector<int8_t> x0(is_sdot ? kR3Bytes : 0), x1(is_sdot ? kR3Bytes : 0);
    std::vector<int8_t> x2(is_sdot ? kR3Bytes : 0), x3(is_sdot ? kR3Bytes : 0);

    for (size_t i = 0; i < kR3M * kR3Bytes; ++i)
        Wt[i] = (uint8_t)((mix32((uint32_t)i + 31337u) >> 16) & 255u);
    for (size_t c = 0; c < kR3K; ++c)
        x[c] = (int32_t)((mix32((uint32_t)c + 55555u) >> 16) & 255u) - 128;

    dispatch_queue_t q = (sched == Sched::Gcd) ? dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) : nullptr;
    std::unique_ptr<PersistentPool> pool;
    if (sched == Sched::Pool) pool = std::make_unique<PersistentPool>();
    std::vector<double> times;
    times.reserve((size_t)reps);
    uint64_t chk = 0;
    const uint8_t *Wtp = Wt.data();
    const int32_t *xp = x.data();
    int32_t *yp = y.data(), *lutp = lut.data();
    int8_t *x0p = x0.data(), *x1p = x1.data(), *x2p = x2.data(), *x3p = x3.data();

    for (int r = -warmup; r < reps; ++r) {
        double t0 = now_ms();
        if (is_sdot) {
            for (size_t b = 0; b < kR3Bytes; ++b) {
                x0p[b] = (int8_t)xp[b * 4 + 0]; x1p[b] = (int8_t)xp[b * 4 + 1];
                x2p[b] = (int8_t)xp[b * 4 + 2]; x3p[b] = (int8_t)xp[b * 4 + 3];
            }
            dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                size_t r0 = kR3M * t / kThreads, r1 = kR3M * (t + 1) / kThreads;
                const int8_t dec_arr[16] = { 0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                const int8x16_t lut4 = vld1q_s8(dec_arr);
                const uint8x16_t m3 = vdupq_n_u8(3);
                for (size_t row = r0; row < r1; ++row) {
                    const uint8_t *wr = Wtp + row * kR3Bytes;
                    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                    int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                    for (size_t b = 0; b < kR3Bytes; b += 16) {
                        uint8x16_t raw = vld1q_u8(wr + b);
                        int8x16_t w0 = vqtbl1q_s8(lut4, vandq_u8(raw, m3));
                        int8x16_t w1 = vqtbl1q_s8(lut4, vandq_u8(vshrq_n_u8(raw, 2), m3));
                        int8x16_t w2 = vqtbl1q_s8(lut4, vandq_u8(vshrq_n_u8(raw, 4), m3));
                        int8x16_t w3 = vqtbl1q_s8(lut4, vshrq_n_u8(raw, 6));
                        a0 = vdotq_s32(a0, w0, vld1q_s8(x0p + b));
                        a1 = vdotq_s32(a1, w1, vld1q_s8(x1p + b));
                        a2 = vdotq_s32(a2, w2, vld1q_s8(x2p + b));
                        a3 = vdotq_s32(a3, w3, vld1q_s8(x3p + b));
                    }
                    yp[row] = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
                }
            });
        } else if (sched == Sched::Single) {
            build_ternary_lut(xp, lutp);
            for (size_t row = 0; row < kR3M; ++row) {
                const uint8_t *wr = Wtp + row * kR3Bytes;
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (size_t b = 0; b < kR3Bytes; b += 4) {
                    s0 += lutp[(b + 0) * 256 + wr[b + 0]];
                    s1 += lutp[(b + 1) * 256 + wr[b + 1]];
                    s2 += lutp[(b + 2) * 256 + wr[b + 2]];
                    s3 += lutp[(b + 3) * 256 + wr[b + 3]];
                }
                yp[row] = (s0 + s1) + (s2 + s3);
            }
        } else {
            build_ternary_lut(xp, lutp);
            dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                size_t r0 = kR3M * t / kThreads, r1 = kR3M * (t + 1) / kThreads;
                for (size_t row = r0; row < r1; ++row) {
                    const uint8_t *wr = Wtp + row * kR3Bytes;
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (size_t b = 0; b < kR3Bytes; b += 4) {
                        s0 += lutp[(b + 0) * 256 + wr[b + 0]];
                        s1 += lutp[(b + 1) * 256 + wr[b + 1]];
                        s2 += lutp[(b + 2) * 256 + wr[b + 2]];
                        s3 += lutp[(b + 3) * 256 + wr[b + 3]];
                    }
                    yp[row] = (s0 + s1) + (s2 + s3);
                }
            });
        }
        double t1 = now_ms();
        if (r >= 0) times.push_back(t1 - t0);
        if (r == reps - 1) {
            uint64_t h = kFnvOffset;
            for (size_t row = 0; row < kR3M; ++row) h = fnv1a_u64(h, (uint64_t)(uint32_t)yp[row]);
            chk = h;
        }
    }
    emit_result(mode, times, chk);
}

// ============================================================================
// R4: Bitwise Crypto Batch — ChaCha 2xQR + IEEE 802.3 CRC32 (2M blocks)
//   Variants: r4_1t_lut, r4_15c_lut_gcd, r4_15c_lut_pool, r4_15c_hwcrc_gcd, r4_15c_hwcrc_pool
// ============================================================================
static constexpr size_t kR4N = 2000000;

static void make_crc32_table(uint32_t tbl[256]) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        tbl[i] = c;
    }
}
static inline uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

static inline uint32_t crc32_u32_lut(uint32_t crc, uint32_t w, const uint32_t tbl[256]) {
    crc = (crc >> 8) ^ tbl[(crc ^ (w & 0xFFu)) & 0xFFu];
    crc = (crc >> 8) ^ tbl[(crc ^ ((w >> 8) & 0xFFu)) & 0xFFu];
    crc = (crc >> 8) ^ tbl[(crc ^ ((w >> 16) & 0xFFu)) & 0xFFu];
    crc = (crc >> 8) ^ tbl[(crc ^ ((w >> 24) & 0xFFu)) & 0xFFu];
    return crc;
}

static inline void chacha_2qr(uint32_t i, uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d) {
    a = i * 0x9E3779B1u + 0x61707865u;
    b = i * 0x85EBCA77u + 0x3320646Eu;
    c = i * 0xC2B2AE3Du + 0x79622D32u;
    d = i * 0x27D4EB2Fu + 0x6B206574u;
    for (int round = 0; round < 2; ++round) {
        a += b; d ^= a; d = rotl32(d, 16);
        c += d; b ^= c; b = rotl32(b, 12);
        a += b; d ^= a; d = rotl32(d, 8);
        c += d; b ^= c; b = rotl32(b, 7);
    }
}

static void run_r4(int reps, int warmup, const char *mode) {
    bool is_hw = (std::strcmp(mode, "r4_15c_hwcrc_gcd") == 0
               || std::strcmp(mode, "r4_15c_hwcrc_pool") == 0);
    Sched sched = Sched::Single;
    if (std::strcmp(mode, "r4_15c_lut_gcd") == 0 || std::strcmp(mode, "r4_15c_hwcrc_gcd") == 0)
        sched = Sched::Gcd;
    else if (std::strcmp(mode, "r4_15c_lut_pool") == 0 || std::strcmp(mode, "r4_15c_hwcrc_pool") == 0)
        sched = Sched::Pool;

    uint32_t tbl[256];
    if (!is_hw) make_crc32_table(tbl);
    const uint32_t *tblp = tbl;
    std::vector<uint32_t> out(kR4N, 0u);
    uint32_t *outp = out.data();
    dispatch_queue_t q = (sched == Sched::Gcd) ? dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0) : nullptr;
    std::unique_ptr<PersistentPool> pool;
    if (sched == Sched::Pool) pool = std::make_unique<PersistentPool>();
    std::vector<double> times;
    times.reserve((size_t)reps);
    uint64_t chk = 0;

    for (int r = -warmup; r < reps; ++r) {
        double t0 = now_ms();
        if (sched == Sched::Single) {
            for (size_t i = 0; i < kR4N; ++i) {
                uint32_t a, b, c, d;
                chacha_2qr((uint32_t)i, a, b, c, d);
                uint32_t crc = 0xFFFFFFFFu;
                crc = crc32_u32_lut(crc, a, tblp);
                crc = crc32_u32_lut(crc, b, tblp);
                crc = crc32_u32_lut(crc, c, tblp);
                crc = crc32_u32_lut(crc, d, tblp);
                outp[i] = crc ^ 0xFFFFFFFFu;
            }
        } else if (!is_hw) {
            dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                size_t i0 = kR4N * t / kThreads, i1 = kR4N * (t + 1) / kThreads;
                for (size_t i = i0; i < i1; ++i) {
                    uint32_t a, b, c, d;
                    chacha_2qr((uint32_t)i, a, b, c, d);
                    uint32_t crc = 0xFFFFFFFFu;
                    crc = crc32_u32_lut(crc, a, tblp);
                    crc = crc32_u32_lut(crc, b, tblp);
                    crc = crc32_u32_lut(crc, c, tblp);
                    crc = crc32_u32_lut(crc, d, tblp);
                    outp[i] = crc ^ 0xFFFFFFFFu;
                }
            });
        } else {
            dispatch_15c(sched, q, pool.get(), [&](size_t t) {
                size_t i0 = kR4N * t / kThreads, i1 = kR4N * (t + 1) / kThreads;
                const uint32x4_t ka = vdupq_n_u32(0x9E3779B1u), ca = vdupq_n_u32(0x61707865u);
                const uint32x4_t kb = vdupq_n_u32(0x85EBCA77u), cb = vdupq_n_u32(0x3320646Eu);
                const uint32x4_t kc = vdupq_n_u32(0xC2B2AE3Du), cc = vdupq_n_u32(0x79622D32u);
                const uint32x4_t kd = vdupq_n_u32(0x27D4EB2Fu), cd = vdupq_n_u32(0x6B206574u);
                size_t i = i0;
                for (; i + 4 <= i1; i += 4) {
                    uint32_t idx_arr[4] = { (uint32_t)i, (uint32_t)(i+1), (uint32_t)(i+2), (uint32_t)(i+3) };
                    uint32x4_t iv = vld1q_u32(idx_arr);
                    uint32x4_t a = vmlaq_u32(ca, iv, ka);
                    uint32x4_t b = vmlaq_u32(cb, iv, kb);
                    uint32x4_t c = vmlaq_u32(cc, iv, kc);
                    uint32x4_t d = vmlaq_u32(cd, iv, kd);
                    for (int round = 0; round < 2; ++round) {
                        a = vaddq_u32(a, b); d = veorq_u32(d, a); d = vorrq_u32(vshlq_n_u32(d, 16), vshrq_n_u32(d, 16));
                        c = vaddq_u32(c, d); b = veorq_u32(b, c); b = vorrq_u32(vshlq_n_u32(b, 12), vshrq_n_u32(b, 20));
                        a = vaddq_u32(a, b); d = veorq_u32(d, a); d = vorrq_u32(vshlq_n_u32(d,  8), vshrq_n_u32(d, 24));
                        c = vaddq_u32(c, d); b = veorq_u32(b, c); b = vorrq_u32(vshlq_n_u32(b,  7), vshrq_n_u32(b, 25));
                    }
                    uint32_t aa[4], ba[4], caa[4], da[4];
                    vst1q_u32(aa, a); vst1q_u32(ba, b); vst1q_u32(caa, c); vst1q_u32(da, d);
                    for (int k = 0; k < 4; ++k) {
                        uint32_t crc = 0xFFFFFFFFu;
                        crc = __crc32w(crc, aa[k]);
                        crc = __crc32w(crc, ba[k]);
                        crc = __crc32w(crc, caa[k]);
                        crc = __crc32w(crc, da[k]);
                        outp[i + (size_t)k] = crc ^ 0xFFFFFFFFu;
                    }
                }
                for (; i < i1; ++i) {
                    uint32_t a, b, c, d;
                    chacha_2qr((uint32_t)i, a, b, c, d);
                    uint32_t crc = 0xFFFFFFFFu;
                    crc = __crc32w(crc, a); crc = __crc32w(crc, b);
                    crc = __crc32w(crc, c); crc = __crc32w(crc, d);
                    outp[i] = crc ^ 0xFFFFFFFFu;
                }
            });
        }
        double t1 = now_ms();
        if (r >= 0) times.push_back(t1 - t0);
        if (r == reps - 1) {
            uint64_t h = kFnvOffset;
            for (size_t i = 0; i < kR4N; ++i) h = fnv1a_u64(h, (uint64_t)outp[i]);
            chk = h;
        }
    }
    emit_result(mode, times, chk);
}

int main(int argc, char **argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: rosetta_cpp <bench> [reps] [warmup]\n"); return 1; }
    std::string b = argv[1];
    int reps = (argc >= 3) ? std::atoi(argv[2]) : 7;
    int warmup = (argc >= 4) ? std::atoi(argv[3]) : 3;
    if (b == "r1_oop_1t") run_r1_oop_1t(reps, warmup);
    else if (b == "r1_soa_1t") run_r1_soa(reps, warmup, Sched::Single, "r1_soa_1t");
    else if (b == "r1_soa_15c_gcd") run_r1_soa(reps, warmup, Sched::Gcd, "r1_soa_15c_gcd");
    else if (b == "r1_soa_15c_pool") run_r1_soa(reps, warmup, Sched::Pool, "r1_soa_15c_pool");
    else if (b == "r2_1t") run_r2(reps, warmup, Sched::Single, false, "r2_1t");
    else if (b == "r2_15c_gcd") run_r2(reps, warmup, Sched::Gcd, false, "r2_15c_gcd");
    else if (b == "r2_15c_pool") run_r2(reps, warmup, Sched::Pool, false, "r2_15c_pool");
    else if (b == "r2_15c_neon_gcd") run_r2(reps, warmup, Sched::Gcd, true, "r2_15c_neon_gcd");
    else if (b == "r2_15c_neon") run_r2(reps, warmup, Sched::Pool, true, "r2_15c_neon");
    else if (b == "r3_dense_1t") run_r3_dense(reps, warmup, "r3_dense_1t");
    else if (b == "r3_dense_15c_neon_gcd") run_r3_dense(reps, warmup, "r3_dense_15c_neon_gcd");
    else if (b == "r3_dense_15c_neon_pool") run_r3_dense(reps, warmup, "r3_dense_15c_neon_pool");
    else if (b == "r3_dense_accel") run_r3_dense(reps, warmup, "r3_dense_accel");
    else if (b == "r3_ternary_1t") run_r3_ternary(reps, warmup, "r3_ternary_1t");
    else if (b == "r3_ternary_15c_gcd") run_r3_ternary(reps, warmup, "r3_ternary_15c_gcd");
    else if (b == "r3_ternary_15c_pool") run_r3_ternary(reps, warmup, "r3_ternary_15c_pool");
    else if (b == "r3_ternary_15c_sdot_gcd") run_r3_ternary(reps, warmup, "r3_ternary_15c_sdot_gcd");
    else if (b == "r3_ternary_15c_sdot_pool") run_r3_ternary(reps, warmup, "r3_ternary_15c_sdot_pool");
    else if (b == "r4_1t_lut") run_r4(reps, warmup, "r4_1t_lut");
    else if (b == "r4_15c_lut_gcd") run_r4(reps, warmup, "r4_15c_lut_gcd");
    else if (b == "r4_15c_lut_pool") run_r4(reps, warmup, "r4_15c_lut_pool");
    else if (b == "r4_15c_hwcrc_gcd") run_r4(reps, warmup, "r4_15c_hwcrc_gcd");
    else if (b == "r4_15c_hwcrc_pool") run_r4(reps, warmup, "r4_15c_hwcrc_pool");
    else { std::fprintf(stderr, "Unknown bench: %s\n", b.c_str()); return 1; }
    return 0;
}
