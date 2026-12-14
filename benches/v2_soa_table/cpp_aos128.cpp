#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <time.h>
#include <vector>

struct alignas(128) EntityAoS128 {
    float px, py, pz;
    float vx, vy, vz;
    float mass, energy;
    uint64_t name_id;
    uint64_t faction_id;
    uint64_t mesh_handle;
    uint64_t anim_state;
    uint64_t ai_bb0, ai_bb1, ai_bb2, ai_bb3;
    uint64_t nav0, nav1, nav2, nav3;
};

static_assert(sizeof(EntityAoS128) == 128, "EntityAoS128 must be exactly 128 bytes");

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void init_entities(std::vector<EntityAoS128>& ents) {
    const size_t n = ents.size();
    for (size_t i = 0; i < n; ++i) {
        float fi = static_cast<float>(i % 1024u);
        ents[i].px = fi * 0.01f;
        ents[i].py = fi * 0.02f;
        ents[i].pz = fi * 0.03f;
        ents[i].vx = 1.0f + fi * 0.001f;
        ents[i].vy = 2.0f - fi * 0.001f;
        ents[i].vz = -0.5f + fi * 0.0005f;
        ents[i].mass = 1.0f + static_cast<float>(i % 7u) * 0.25f;
        ents[i].energy = 0.0f;
        ents[i].name_id = static_cast<uint64_t>(i) * 3ULL + 1ULL;
        ents[i].faction_id = static_cast<uint64_t>(i) & 15ULL;
        ents[i].mesh_handle = 0;
        ents[i].anim_state = 0;
        ents[i].ai_bb0 = ents[i].ai_bb1 = ents[i].ai_bb2 = ents[i].ai_bb3 = 0;
        ents[i].nav0 = ents[i].nav1 = ents[i].nav2 = ents[i].nav3 = 0;
    }
}

__attribute__((noinline))
static void step_aos_st(EntityAoS128* __restrict ents, size_t n, float dt, float damping, float gravity) {
    for (size_t i = 0; i < n; ++i) {
        float vx = ents[i].vx * damping;
        float vy = (ents[i].vy - gravity * dt) * damping;
        float vz = ents[i].vz * damping;
        ents[i].vx = vx;
        ents[i].vy = vy;
        ents[i].vz = vz;
        ents[i].px = ents[i].px + vx * dt;
        ents[i].py = ents[i].py + vy * dt;
        ents[i].pz = ents[i].pz + vz * dt;
        ents[i].energy = 0.5f * ents[i].mass * (vx * vx + vy * vy + vz * vz);
    }
}

__attribute__((noinline))
static void step_aos_mt(EntityAoS128* __restrict ents, size_t n, float dt, float damping, float gravity) {
    constexpr size_t kChunks = 16;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(kChunks, q, ^(size_t c) {
        size_t s0 = c * n / kChunks;
        size_t s1 = (c + 1) * n / kChunks;
        for (size_t i = s0; i < s1; ++i) {
            float vx = ents[i].vx * damping;
            float vy = (ents[i].vy - gravity * dt) * damping;
            float vz = ents[i].vz * damping;
            ents[i].vx = vx;
            ents[i].vy = vy;
            ents[i].vz = vz;
            ents[i].px = ents[i].px + vx * dt;
            ents[i].py = ents[i].py + vy * dt;
            ents[i].pz = ents[i].pz + vz * dt;
            ents[i].energy = 0.5f * ents[i].mass * (vx * vx + vy * vy + vz * vz);
        }
    });
}

int main() {
    constexpr size_t N = 1000000;
    constexpr size_t STEPS = 100;
    constexpr float DT = 0.016f;
    constexpr float DAMP = 0.999f;
    constexpr float GRAV = 9.81f;

    std::vector<EntityAoS128> ents(N);

    // 1. Standard 128B AAA C++20 AoS (single-threaded)
    init_entities(ents);
    for (size_t w = 0; w < 5; ++w) step_aos_st(ents.data(), N, DT, DAMP, GRAV);
    uint64_t t0 = now_ns();
    for (size_t s = 0; s < STEPS; ++s) step_aos_st(ents.data(), N, DT, DAMP, GRAV);
    uint64_t t1 = now_ns();
    double e_st = 0.0;
    for (size_t i = 0; i < N; ++i) e_st += static_cast<double>(ents[i].energy);
    uint64_t cold_st = ents[0].name_id + ents[N - 1].name_id + ents[N - 1].faction_id;
    double ms_st = static_cast<double>(t1 - t0) / 1e6;
    printf("C++20 128B AoS (ST -O3 -ffast-math): %.3f ms  (%.1f M ent/s)  energy=%.2f  cold_chk=%llu\n",
           ms_st, (static_cast<double>(N * STEPS) / static_cast<double>(t1 - t0)) * 1e3,
           e_st, static_cast<unsigned long long>(cold_st));

    // 2. Multi-threaded 128B AAA C++20 AoS (GCD 16-chunk)
    init_entities(ents);
    for (size_t w = 0; w < 5; ++w) step_aos_mt(ents.data(), N, DT, DAMP, GRAV);
    uint64_t t2 = now_ns();
    for (size_t s = 0; s < STEPS; ++s) step_aos_mt(ents.data(), N, DT, DAMP, GRAV);
    uint64_t t3 = now_ns();
    double e_mt = 0.0;
    for (size_t i = 0; i < N; ++i) e_mt += static_cast<double>(ents[i].energy);
    uint64_t cold_mt = ents[0].name_id + ents[N - 1].name_id + ents[N - 1].faction_id;
    double ms_mt = static_cast<double>(t3 - t2) / 1e6;
    printf("C++20 128B AoS (MT GCD 16-chunk):    %.3f ms  (%.1f M ent/s)  energy=%.2f  cold_chk=%llu\n",
           ms_mt, (static_cast<double>(N * STEPS) / static_cast<double>(t3 - t2)) * 1e3,
           e_mt, static_cast<unsigned long long>(cold_mt));

    return 0;
}
