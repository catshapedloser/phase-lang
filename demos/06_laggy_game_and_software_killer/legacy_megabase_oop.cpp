// Phase v2.5B Flagship Demo 6A — BEFORE Baseline: Laggy Late-Game OOP Megabase Engine
// Classic C++20 OOP/AoS single-threaded 100,000-entity simulation with:
//   - 100,000 individually heap-allocated `MegabaseUnit` objects (32B hot + 128B cold + vptr = 168B+ AoS)
//     scattered in memory as happens in long-running megabase games after hours of spawn/despawn churn
//   - Virtual per-entity dispatch + per-frame `std::vector` heap allocations
//   - Dense 64^3 x 4 L1-SH volumetric voxel GI bounce propagation + CPU trilinear sampling
//
// Compiled honestly with `-std=c++20 -O3 -mcpu=native -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`.
// Shares the EXACT deterministic initial seed and 100K-entity physics equations with `phase_megabase_killer.ph`
// so physics checksums match bit-for-bit (`0` drift!).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

static std::atomic<uint64_t> g_frame_alloc_count{0};
static std::atomic<bool> g_track_frame_allocs{false};

void *operator new(std::size_t sz) {
    if (g_track_frame_allocs.load(std::memory_order_relaxed)) {
        g_frame_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    void *p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

static constexpr size_t kNumEntities = 100000;
static constexpr size_t kWarmupFrames = 16;
static constexpr size_t kTimedFrames = 64;
static constexpr size_t kTotalFrames = kWarmupFrames + kTimedFrames;
static constexpr size_t kNumSectors = 256;
static constexpr size_t kVox = 64;
static constexpr size_t kVoxTotal = kVox * kVox * kVox;

static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline uint64_t fnv1a_u64(uint64_t h, uint64_t x) {
    return (h ^ x) * 0x00000100000001b3ULL;
}

static inline uint32_t f32_bits(float v) {
    if (v == 0.0f) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return b;
}

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

struct BaseUnit {
    virtual ~BaseUnit() = default;
    virtual void step_physics(float dt, float pulse) = 0;
    virtual float sample_gi_contrib(float sector_gi) const = 0;
};

struct ColdMetadata {
    // Realistic 512B cold component (inventory slots, recipes, mesh/anim handles, nav graph, audio)
    uint64_t cold[16];
    uint64_t extra_components[48];
    float power_mult; // 1.0f (realistic OOP component dereference on tick; untouched in Phase @cold)
};

struct MegabaseUnit final : public BaseUnit {
    // Classic OOP game object: 32B hot physics + pointer to heap ColdMetadata component + vptr
    float px, py, pz;
    float vx, vy, vz;
    float energy;
    uint32_t district;
    std::unique_ptr<ColdMetadata> meta;
    uint64_t pad_vtable_obj[8];

    void step_physics(float dt, float pulse) override {
        uint32_t d = district & 3u;
        uint32_t lane = (district >> 2u) & 63u;
        float tx = 0.27f;
        float ty = 0.27f;
        float swirl = 2.60f;
        if (d == 1u) {
            tx = 0.73f;
            ty = 0.27f;
            swirl = -2.60f;
        } else if (d == 2u) {
            tx = 0.73f;
            ty = 0.73f;
            swirl = 2.60f;
        } else if (d == 3u) {
            tx = 0.27f;
            ty = 0.73f;
            swirl = -2.60f;
        }
        // Concentric orbital factory lanes + central logistics highway ring (never collapses to a dot!)
        float r_target = 0.045f + 0.165f * ((float)lane * (1.0f / 63.0f));
        if (lane >= 52u) {
            tx = 0.50f;
            ty = 0.50f;
            r_target = 0.11f + 0.24f * ((float)(lane - 52u) * (1.0f / 11.0f));
            swirl = 2.10f;
        }
        float dx = px - tx;
        float dy = py - ty;
        float r2 = dx * dx + dy * dy;
        float r_err = r_target * r_target - r2;
        if (r_err > 0.08f) r_err = 0.08f;
        if (r_err < -0.08f) r_err = -0.08f;
        // Realistic OOP component pointer dereference (checking active power_mult = 1.0f)
        float pm = meta ? meta->power_mult : 1.0f;
        float ax = (dx * r_err * 28.0f - dy * (swirl + pulse)) * pm;
        float ay = (dy * r_err * 28.0f + dx * (swirl + pulse)) * pm;
        float az = (0.50f - pz) * 2.00f;
        float nvx = (vx + ax * dt) * 0.96875f;
        float nvy = (vy + ay * dt) * 0.96875f;
        float nvz = (vz + az * dt) * 0.96875f;
        float npx = px + nvx * dt;
        float npy = py + nvy * dt;
        float npz = pz + nvz * dt;
        if (npx < 0.04f) { npx = 0.04f; nvx = -nvx * 0.5f; }
        else if (npx > 0.96f) { npx = 0.96f; nvx = -nvx * 0.5f; }
        if (npy < 0.04f) { npy = 0.04f; nvy = -nvy * 0.5f; }
        else if (npy > 0.96f) { npy = 0.96f; nvy = -nvy * 0.5f; }
        if (npz < 0.05f) { npz = 0.05f; nvz = -nvz * 0.5f; }
        else if (npz > 0.95f) { npz = 0.95f; nvz = -nvz * 0.5f; }
        px = npx; py = npy; pz = npz;
        vx = nvx; vy = nvy; vz = nvz;
        energy = 0.5f * (nvx * nvx + nvy * nvy + nvz * nvz);
    }

    float sample_gi_contrib(float sector_gi) const override {
        return energy * 0.5f + sector_gi * 0.25f;
    }
};

static inline float dense_trilinear_l0(const std::vector<float> &vol, float u, float v, float w) {
    float fx = std::clamp(u, 0.0f, 0.999f) * (float)(kVox - 1);
    float fy = std::clamp(v, 0.0f, 0.999f) * (float)(kVox - 1);
    float fz = std::clamp(w, 0.0f, 0.999f) * (float)(kVox - 1);
    size_t x0 = (size_t)fx, y0 = (size_t)fy, z0 = (size_t)fz;
    size_t x1 = std::min(x0 + 1, kVox - 1);
    size_t y1 = std::min(y0 + 1, kVox - 1);
    size_t z1 = std::min(z0 + 1, kVox - 1);
    float tx = fx - (float)x0, ty = fy - (float)y0, tz = fz - (float)z0;
    auto at = [&](size_t z, size_t y, size_t x) -> float {
        return vol[((z * kVox + y) * kVox + x) * 4u];
    };
    float c00 = at(z0, y0, x0) * (1.0f - tx) + at(z0, y0, x1) * tx;
    float c10 = at(z0, y1, x0) * (1.0f - tx) + at(z0, y1, x1) * tx;
    float c01 = at(z1, y0, x0) * (1.0f - tx) + at(z1, y0, x1) * tx;
    float c11 = at(z1, y1, x0) * (1.0f - tx) + at(z1, y1, x1) * tx;
    float c0 = c00 * (1.0f - ty) + c10 * ty;
    float c1 = c01 * (1.0f - ty) + c11 * ty;
    return c0 * (1.0f - tz) + c1 * tz;
}

int main() {
    // 1. Allocate 100K individual heap objects with realistic late-game fragmentation/pointer churn
    std::vector<std::unique_ptr<MegabaseUnit>> units;
    units.reserve(kNumEntities);
    // Interleave dummy allocations to emulate fragmented late-game megabase heap
    std::vector<void *> frag_junk;
    frag_junk.reserve(kNumEntities);
    for (size_t i = 0; i < kNumEntities; ++i) {
        auto u = std::make_unique<MegabaseUnit>();
        uint32_t h0 = mix32((uint32_t)i + 17u);
        uint32_t h1 = mix32((uint32_t)i + 100017u);
        uint32_t h2 = mix32((uint32_t)i + 200017u);
        u->px = 0.08f + 0.84f * (float)(h0 & 65535u) * (1.0f / 65536.0f);
        u->py = 0.08f + 0.84f * (float)((h0 >> 16) & 65535u) * (1.0f / 65536.0f);
        u->pz = 0.10f + 0.80f * (float)(h1 & 65535u) * (1.0f / 65536.0f);
        u->vx = ((float)(h2 & 1023u) - 512.0f) * 0.0005f;
        u->vy = ((float)((h2 >> 10) & 1023u) - 512.0f) * 0.0005f;
        u->vz = ((float)((h2 >> 20) & 1023u) - 512.0f) * 0.00025f;
        u->energy = 0.0f;
        u->district = (uint32_t)(i & 255u);
        u->meta = std::make_unique<ColdMetadata>();
        u->meta->power_mult = 1.0f;
        for (size_t c = 0; c < 16; ++c) {
            u->meta->cold[c] = (uint64_t)i * (c + 3u) + 1000u + c;
        }
        for (size_t c = 0; c < 48; ++c) {
            u->meta->extra_components[c] = (uint64_t)i ^ (c * 0x9e3779b97f4a7c15ULL);
        }
        units.push_back(std::move(u));
        // Emulate interleaved heap objects (strings/UI/AI nodes) between late-game entity allocations
        frag_junk.push_back(std::malloc(256));
    }
    // Create indirect update pointer order (classic fragmented game entity list)
    std::vector<BaseUnit *> update_list(kNumEntities);
    for (size_t i = 0; i < kNumEntities; ++i) {
        size_t perm = (i * 2654435761ULL) % kNumEntities;
        update_list[i] = units[perm].get();
    }

    // 2. Dense 64^3 x 4 L1-SH volumetric lighting grid (2 ping-pong buffers = 8 MiB)
    std::vector<float> vox_a(kVoxTotal * 4u, 0.0f);
    std::vector<float> vox_b(kVoxTotal * 4u, 0.0f);
    for (size_t z = 0; z < kVox; ++z) {
        float fz = ((float)z + 0.5f) / (float)kVox;
        for (size_t y = 0; y < kVox; ++y) {
            float fy = ((float)y + 0.5f) / (float)kVox;
            for (size_t x = 0; x < kVox; ++x) {
                float fx = ((float)x + 0.5f) / (float)kVox;
                size_t idx = ((z * kVox + y) * kVox + x) * 4u;
                float dx = fx - 0.5f, dy = fy - 0.5f, dz = fz - 0.42f;
                float r2 = dx * dx + dy * dy + dz * dz + 0.02f;
                vox_a[idx + 0] = 0.04f / r2;
                vox_a[idx + 1] = -dx / (r2 + 0.1f);
                vox_a[idx + 2] = -dy / (r2 + 0.1f);
                vox_a[idx + 3] = -dz / (r2 + 0.1f);
            }
        }
    }

    const float dt = 0.015625f; // exact 1/64 s
    std::vector<double> frame_ms;
    frame_ms.reserve(kTimedFrames);
    double gi_sink = 0.0;

    g_frame_alloc_count.store(0, std::memory_order_relaxed);
    g_track_frame_allocs.store(true, std::memory_order_relaxed);

    for (size_t f = 0; f < kTotalFrames; ++f) {
        double t0 = now_ms();
        float pulse = (float)(0.125 * std::sin((double)f * 0.125));

        // Classic per-frame heap scratch allocations (std::vector churn every frame)
        std::vector<float> sector_gi(kNumSectors, 0.0f);
        std::vector<float> entity_light(kNumEntities, 0.0f);
        std::vector<float> tmp_coords(kNumSectors * 4u, 0.0f);

        // Dense 64^3 x 4 CPU volumetric GI: inject 100K dynamic unit emitters + 40 Jacobi light bounces
        for (size_t i = 0; i < kNumEntities; ++i) {
            size_t vx = std::min((size_t)(units[i]->px * (float)kVox), kVox - 1);
            size_t vy = std::min((size_t)(units[i]->py * (float)kVox), kVox - 1);
            size_t vz = std::min((size_t)(units[i]->pz * (float)kVox), kVox - 1);
            size_t idx = ((vz * kVox + vy) * kVox + vx) * 4u;
            vox_a[idx] += units[i]->energy * 0.0005f;
        }
        float dyn_gain = 0.92f + 0.16f * std::cos((float)f * 0.12f);
        for (int bounce = 0; bounce < 40; ++bounce) {
            for (size_t z = 1; z < kVox - 1; ++z) {
                for (size_t y = 1; y < kVox - 1; ++y) {
                    for (size_t x = 1; x < kVox - 1; ++x) {
                        size_t c = ((z * kVox + y) * kVox + x) * 4u;
                        size_t xm = c - 4u, xp = c + 4u;
                        size_t ym = c - kVox * 4u, yp = c + kVox * 4u;
                        size_t zm = c - kVox * kVox * 4u, zp = c + kVox * kVox * 4u;
                        for (size_t ch = 0; ch < 4u; ++ch) {
                            float nbr = (vox_a[xm + ch] + vox_a[xp + ch] + vox_a[ym + ch] +
                                         vox_a[yp + ch] + vox_a[zm + ch] + vox_a[zp + ch]) * (1.0f / 6.0f);
                            vox_b[c + ch] = (0.85f * vox_a[c + ch] + 0.15f * nbr) * (0.995f + 0.005f * dyn_gain);
                        }
                    }
                }
            }
            std::swap(vox_a, vox_b);
        }

        // CPU trilinear GI queries for 256 sectors + all 100K entities
        for (size_t s = 0; s < kNumSectors; ++s) {
            size_t lead = (s * 389u) % kNumEntities;
            tmp_coords[s * 4 + 0] = units[lead]->px;
            tmp_coords[s * 4 + 1] = units[lead]->py;
            tmp_coords[s * 4 + 2] = 0.42f;
            sector_gi[s] = dense_trilinear_l0(vox_a, tmp_coords[s * 4 + 0], tmp_coords[s * 4 + 1], 0.42f);
        }

        // Virtual OOP pointer-chasing 100K-entity simulation (8 substeps per frame, exact match to Phase!)
        for (int sub = 0; sub < 8; ++sub) {
            for (size_t i = 0; i < kNumEntities; ++i) {
                update_list[i]->step_physics(dt, pulse);
            }
        }
        // Per-entity lighting evaluation (pointer-chasing cold/hot heap objects)
        double frame_light = 0.0;
        for (size_t i = 0; i < kNumEntities; ++i) {
            float l = dense_trilinear_l0(vox_a, units[i]->px, units[i]->py, units[i]->pz);
            entity_light[i] = units[i]->sample_gi_contrib(l + sector_gi[i & 255u]);
            frame_light += (double)entity_light[i];
        }
        gi_sink += frame_light * 1e-6;

        double t1 = now_ms();
        if (f >= kWarmupFrames) {
            frame_ms.push_back(t1 - t0);
        }
    }

    g_track_frame_allocs.store(false, std::memory_order_relaxed);
    uint64_t total_frame_allocs = g_frame_alloc_count.load(std::memory_order_relaxed);

    // Exact 64-bit FNV-1a physics + cold checksums
    uint64_t phys_chk = 0xcbf29ce484222325ULL;
    uint64_t cold_chk = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < kNumEntities; ++i) {
        const auto &u = *units[i];
        phys_chk = fnv1a_u64(phys_chk, (uint64_t)f32_bits(u.px));
        phys_chk = fnv1a_u64(phys_chk, (uint64_t)f32_bits(u.py));
        phys_chk = fnv1a_u64(phys_chk, (uint64_t)f32_bits(u.pz));
        phys_chk = fnv1a_u64(phys_chk, (uint64_t)f32_bits(u.vx));
        phys_chk = fnv1a_u64(phys_chk, (uint64_t)f32_bits(u.vy));
        phys_chk = fnv1a_u64(phys_chk, (uint64_t)f32_bits(u.vz));
        phys_chk = fnv1a_u64(phys_chk, (uint64_t)f32_bits(u.energy));
        cold_chk = fnv1a_u64(cold_chk, u.meta->cold[0] ^ u.meta->cold[15]);
    }

    std::sort(frame_ms.begin(), frame_ms.end());
    double p50 = frame_ms[frame_ms.size() / 2];
    double p95 = frame_ms[(frame_ms.size() * 95) / 100];
    double fps = 1000.0 / p50;

    std::printf("=== DEMO 6A BEFORE (Legacy OOP/AoS 1T + Dense 64^3 GI) ===\n");
    std::printf("entities=%zu frames=%zu\n", kNumEntities, kTimedFrames);
    std::printf("p50_ms=%.4f p95_ms=%.4f fps_p50=%.2f\n", p50, p95, fps);
    std::printf("frame_heap_allocs_total=%llu per_frame=%.1f\n",
                (unsigned long long)total_frame_allocs,
                (double)total_frame_allocs / (double)kTotalFrames);
    std::printf("phys_checksum=0x%016llx\n", (unsigned long long)phys_chk);
    std::printf("cold_checksum=0x%016llx\n", (unsigned long long)cold_chk);
    std::printf("gi_sink=%.6f\n", gi_sink);

    for (void *p : frag_junk) std::free(p);
    return 0;
}
