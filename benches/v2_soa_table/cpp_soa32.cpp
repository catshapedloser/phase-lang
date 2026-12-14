#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

template <typename T>
static T* alloc_aligned128(size_t n) {
    void* ptr = nullptr;
    size_t bytes = n * sizeof(T);
    size_t aligned_bytes = (bytes + 127u) & ~static_cast<size_t>(127u);
    if (posix_memalign(&ptr, 128, aligned_bytes) != 0 || ptr == nullptr) {
        std::abort();
    }
    std::memset(ptr, 0, aligned_bytes);
    return static_cast<T*>(ptr);
}

struct EntitiesSoA32 {
    size_t n;
    uint8_t* hot_slab;
    uint8_t* cold_slab;
    // 32B/entity hot physics columns (single 128B-aligned hot slab, avoiding 16KB page-offset L1 aliasing)
    float* px;
    float* py;
    float* pz;
    float* vx;
    float* vy;
    float* vz;
    float* mass;
    float* energy;
    // 96B/entity cold metadata columns (separate 128B-aligned cold slab, untouched in hot tick)
    uint64_t* name_id;
    uint64_t* faction_id;
    uint64_t* mesh_handle;
    uint64_t* anim_state;
    uint64_t* ai_bb0;
    uint64_t* ai_bb1;
    uint64_t* ai_bb2;
    uint64_t* ai_bb3;
    uint64_t* nav0;
    uint64_t* nav1;
    uint64_t* nav2;
    uint64_t* nav3;

    explicit EntitiesSoA32(size_t count) : n(count) {
        const size_t f32_col_bytes = ((n * sizeof(float)) + 127u) & ~static_cast<size_t>(127u);
        const size_t u64_col_bytes = ((n * sizeof(uint64_t)) + 127u) & ~static_cast<size_t>(127u);
        hot_slab = alloc_aligned128<uint8_t>(8u * f32_col_bytes);
        cold_slab = alloc_aligned128<uint8_t>(12u * u64_col_bytes);
        px     = reinterpret_cast<float*>(hot_slab + 0u * f32_col_bytes);
        py     = reinterpret_cast<float*>(hot_slab + 1u * f32_col_bytes);
        pz     = reinterpret_cast<float*>(hot_slab + 2u * f32_col_bytes);
        vx     = reinterpret_cast<float*>(hot_slab + 3u * f32_col_bytes);
        vy     = reinterpret_cast<float*>(hot_slab + 4u * f32_col_bytes);
        vz     = reinterpret_cast<float*>(hot_slab + 5u * f32_col_bytes);
        mass   = reinterpret_cast<float*>(hot_slab + 6u * f32_col_bytes);
        energy = reinterpret_cast<float*>(hot_slab + 7u * f32_col_bytes);
        name_id     = reinterpret_cast<uint64_t*>(cold_slab + 0u * u64_col_bytes);
        faction_id  = reinterpret_cast<uint64_t*>(cold_slab + 1u * u64_col_bytes);
        mesh_handle = reinterpret_cast<uint64_t*>(cold_slab + 2u * u64_col_bytes);
        anim_state  = reinterpret_cast<uint64_t*>(cold_slab + 3u * u64_col_bytes);
        ai_bb0      = reinterpret_cast<uint64_t*>(cold_slab + 4u * u64_col_bytes);
        ai_bb1      = reinterpret_cast<uint64_t*>(cold_slab + 5u * u64_col_bytes);
        ai_bb2      = reinterpret_cast<uint64_t*>(cold_slab + 6u * u64_col_bytes);
        ai_bb3      = reinterpret_cast<uint64_t*>(cold_slab + 7u * u64_col_bytes);
        nav0        = reinterpret_cast<uint64_t*>(cold_slab + 8u * u64_col_bytes);
        nav1        = reinterpret_cast<uint64_t*>(cold_slab + 9u * u64_col_bytes);
        nav2        = reinterpret_cast<uint64_t*>(cold_slab + 10u * u64_col_bytes);
        nav3        = reinterpret_cast<uint64_t*>(cold_slab + 11u * u64_col_bytes);
    }

    ~EntitiesSoA32() {
        std::free(hot_slab);
        std::free(cold_slab);
    }
};

static void init_entities(EntitiesSoA32& e) {
    for (size_t i = 0; i < e.n; ++i) {
        float fi = static_cast<float>(i % 1024u);
        e.px[i] = fi * 0.01f;
        e.py[i] = fi * 0.02f;
        e.pz[i] = fi * 0.03f;
        e.vx[i] = 1.0f + fi * 0.001f;
        e.vy[i] = 2.0f - fi * 0.001f;
        e.vz[i] = -0.5f + fi * 0.0005f;
        e.mass[i] = 1.0f + static_cast<float>(i % 7u) * 0.25f;
        e.energy[i] = 0.0f;
        e.name_id[i] = static_cast<uint64_t>(i) * 3ULL + 1ULL;
        e.faction_id[i] = static_cast<uint64_t>(i) & 15ULL;
    }
}

__attribute__((noinline))
static void step_soa_range(
    float* __restrict px,
    float* __restrict py,
    float* __restrict pz,
    float* __restrict vx,
    float* __restrict vy,
    float* __restrict vz,
    const float* __restrict mass,
    float* __restrict energy,
    size_t s0,
    size_t s1,
    float dt,
    float damping,
    float gravity
) {
    px = static_cast<float*>(__builtin_assume_aligned(px, 128));
    py = static_cast<float*>(__builtin_assume_aligned(py, 128));
    pz = static_cast<float*>(__builtin_assume_aligned(pz, 128));
    vx = static_cast<float*>(__builtin_assume_aligned(vx, 128));
    vy = static_cast<float*>(__builtin_assume_aligned(vy, 128));
    vz = static_cast<float*>(__builtin_assume_aligned(vz, 128));
    mass = static_cast<const float*>(__builtin_assume_aligned(mass, 128));
    energy = static_cast<float*>(__builtin_assume_aligned(energy, 128));
    const float gdt = gravity * dt;
    for (size_t i = s0; i < s1; ++i) {
        float lvx = vx[i] * damping;
        float lvy = (vy[i] - gdt) * damping;
        float lvz = vz[i] * damping;
        vx[i] = lvx;
        vy[i] = lvy;
        vz[i] = lvz;
        px[i] = px[i] + lvx * dt;
        py[i] = py[i] + lvy * dt;
        pz[i] = pz[i] + lvz * dt;
        energy[i] = 0.5f * mass[i] * (lvx * lvx + lvy * lvy + lvz * lvz);
    }
}

__attribute__((noinline))
static void step_soa_st(EntitiesSoA32& e, float dt, float damping, float gravity) {
    step_soa_range(e.px, e.py, e.pz, e.vx, e.vy, e.vz, e.mass, e.energy, 0, e.n, dt, damping, gravity);
}

__attribute__((noinline))
static void step_soa_mt(EntitiesSoA32& e, size_t chunks, float dt, float damping, float gravity) {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    float* px = e.px;
    float* py = e.py;
    float* pz = e.pz;
    float* vx = e.vx;
    float* vy = e.vy;
    float* vz = e.vz;
    const float* mass = e.mass;
    float* energy = e.energy;
    const size_t n = e.n;
    const size_t base = n / chunks;
    const size_t rem = n % chunks;
    dispatch_apply(chunks, q, ^(size_t c) {
        size_t s0 = c * base + (c < rem ? c : rem);
        size_t s1 = s0 + base + (c < rem ? 1u : 0u);
        step_soa_range(px, py, pz, vx, vy, vz, mass, energy, s0, s1, dt, damping, gravity);
    });
}

int main() {
    constexpr size_t N = 1000000;
    constexpr size_t STEPS = 100;
    constexpr float DT = 0.016f;
    constexpr float DAMP = 0.999f;
    constexpr float GRAV = 9.81f;

    long ncpu_raw = sysconf(_SC_NPROCESSORS_ONLN);
    size_t ncpu = (ncpu_raw > 0) ? static_cast<size_t>(ncpu_raw) : 1u;

    EntitiesSoA32 ents(N);

    // 1. Hand-written C++20 SoA (32B hot / 96B cold, single-threaded)
    init_entities(ents);
    for (size_t w = 0; w < 5; ++w) step_soa_st(ents, DT, DAMP, GRAV);
    uint64_t t0 = now_ns();
    for (size_t s = 0; s < STEPS; ++s) step_soa_st(ents, DT, DAMP, GRAV);
    uint64_t t1 = now_ns();
    double e_st = 0.0;
    for (size_t i = 0; i < N; ++i) e_st += static_cast<double>(ents.energy[i]);
    uint64_t cold_st = ents.name_id[0] + ents.name_id[N - 1] + ents.faction_id[N - 1];
    double ms_st = static_cast<double>(t1 - t0) / 1e6;
    printf("C++20 32B SoA (ST -O3 -ffast-math):  %.3f ms  (%.1f M ent/s)  energy=%.2f  cold_chk=%llu\n",
           ms_st, (static_cast<double>(N * STEPS) / static_cast<double>(t1 - t0)) * 1e3,
           e_st, static_cast<unsigned long long>(cold_st));

    // 2. Hand-written C++20 SoA (32B hot / 96B cold, MT GCD ncpu-chunk — exact scheduler parity)
    init_entities(ents);
    for (size_t w = 0; w < 5; ++w) step_soa_mt(ents, ncpu, DT, DAMP, GRAV);
    uint64_t t2 = now_ns();
    for (size_t s = 0; s < STEPS; ++s) step_soa_mt(ents, ncpu, DT, DAMP, GRAV);
    uint64_t t3 = now_ns();
    double e_mt = 0.0;
    for (size_t i = 0; i < N; ++i) e_mt += static_cast<double>(ents.energy[i]);
    uint64_t cold_mt = ents.name_id[0] + ents.name_id[N - 1] + ents.faction_id[N - 1];
    double ms_mt = static_cast<double>(t3 - t2) / 1e6;
    printf("C++20 32B SoA (MT GCD %zu-chunk):     %.3f ms  (%.1f M ent/s)  energy=%.2f  cold_chk=%llu\n",
           ncpu, ms_mt, (static_cast<double>(N * STEPS) / static_cast<double>(t3 - t2)) * 1e3,
           e_mt, static_cast<unsigned long long>(cold_mt));

    return 0;
}
