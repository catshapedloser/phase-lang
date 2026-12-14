// ============================================================================
// PhaseCraft — Track 10B Flagship Demo 7 BEFORE Baseline (Honest C++20 OOP)
// Compiled with FULL optimization: `clang++ -std=c++20 -O3 -mcpu=native`
//
// Realistic indie/AAA legacy OOP voxel engine architecture (NO artificial sleeps!):
//   - `std::unordered_map<uint64_t, std::unique_ptr<Chunk>>` chunk lookup
//   - Per-voxel `Block` OOP struct (16B/voxel = 256 KiB/chunk, overflows L1!)
//   - Single-threaded `std::deque<Pos3>` BFS skylight + torchlight flood-fill
//   - Single-threaded `std::vector<Quad>` 2D greedy chunk meshing (per-chunk heap alloc)
//   - `std::vector<std::unique_ptr<Mob>>` polymorphic 160B heap-scattered mobs (`virtual tick`)
//
// MUST produce 100% BIT-EXACT identical 64-bit FNV-1a checksums across all 5 hashes:
//   voxel_hash, light_hash, mesh_hash, mob_hot_hash, mob_cold_hash (`0` drift vs AFTER!)
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

static constexpr int CX = 32;
static constexpr int CZ = 32;
static constexpr int N_CHUNKS = CX * CZ; // 1,024
static constexpr int CW = 16;
static constexpr int CH = 64;
static constexpr int CD = 16;
static constexpr int CHUNK_VOL = CW * CH * CD; // 16,384
static constexpr int WX = CX * CW; // 512
static constexpr int WY = CH;      // 64
static constexpr int WZ = CZ * CD; // 512
static constexpr int SEA_LEVEL = 18;

static constexpr int N_MOBS = 32768;
static constexpr int WARMUP_FRAMES = 8;
static constexpr int TIMED_FRAMES = 64;
static constexpr int TOTAL_FRAMES = WARMUP_FRAMES + TIMED_FRAMES;

enum BlockId : uint8_t {
    BLK_AIR = 0,
    BLK_GRASS = 1,
    BLK_DIRT = 2,
    BLK_STONE = 3,
    BLK_OAK_LOG = 4,
    BLK_LEAVES = 5,
    BLK_WATER = 6,
    BLK_LAVA = 7,
    BLK_TORCH = 8,
    BLK_TNT = 9,
    BLK_BEDROCK = 10,
    BLK_SAND = 11,
    BLK_SCORCHED = 12,
    BLK_SNOW = 13,
};

static inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static inline uint64_t fnv1a_u64(uint64_t h, uint64_t x) {
    return (h ^ x) * 0x00000100000001b3ULL;
}

static inline uint32_t f32_bits(float v) {
    if (v == 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

static inline bool is_opaque(uint8_t b) {
    return b == BLK_GRASS || b == BLK_DIRT || b == BLK_STONE || b == BLK_OAK_LOG ||
           b == BLK_LAVA || b == BLK_TNT || b == BLK_BEDROCK || b == BLK_SAND ||
           b == BLK_SCORCHED || b == BLK_SNOW;
}

static inline bool is_walkable_ground(uint8_t b) {
    return b == BLK_GRASS || b == BLK_DIRT || b == BLK_STONE || b == BLK_SAND ||
           b == BLK_SCORCHED || b == BLK_SNOW || b == BLK_BEDROCK || b == BLK_TNT ||
           b == BLK_WATER || b == BLK_LAVA;
}

static inline uint8_t light_atten(uint8_t b) {
    if (b == BLK_AIR || b == BLK_TORCH) return 1;
    if (b == BLK_LEAVES || b == BLK_WATER) return 2;
    return 16;
}

static inline uint8_t block_emissive(uint8_t b) {
    if (b == BLK_LAVA) return 15;
    if (b == BLK_TORCH) return 14;
    return 0;
}

static inline int32_t hash2i(int32_t ix, int32_t iz, uint32_t seed) {
    uint32_t h = mix32(((uint32_t)ix * 374761393u) ^ ((uint32_t)iz * 668265263u) ^ (seed * 0x9e3779b9u));
    return (int32_t)(h & 0x3FFu);
}

static inline int32_t smooth_i(int32_t t, int shift) {
    int32_t s = 1 << shift;
    return (t * t * (3 * s - 2 * t)) >> (2 * shift);
}

static int32_t value_noise_2d(int32_t x, int32_t z, int shift, uint32_t seed) {
    int32_t mask = (1 << shift) - 1;
    int32_t x0 = x >> shift;
    int32_t z0 = z >> shift;
    int32_t fx = smooth_i(x & mask, shift);
    int32_t fz = smooth_i(z & mask, shift);
    int32_t v00 = hash2i(x0, z0, seed);
    int32_t v10 = hash2i(x0 + 1, z0, seed);
    int32_t v01 = hash2i(x0, z0 + 1, seed);
    int32_t v11 = hash2i(x0 + 1, z0 + 1, seed);
    int32_t a = v00 + (((v10 - v00) * fx) >> shift);
    int32_t b = v01 + (((v11 - v01) * fx) >> shift);
    return a + (((b - a) * fz) >> shift);
}

static int terrain_height(int wx, int wz) {
    int32_t x = wx;
    int32_t z = wz;
    int32_t n0 = value_noise_2d(x, z, 6, 101);
    int32_t n1 = value_noise_2d(x, z, 5, 202);
    int32_t n2 = value_noise_2d(x, z, 4, 303);
    int32_t h = 11 + ((n0 * 18 + n1 * 9 + n2 * 4) >> 10);

    int32_t ldx = x - 242, ldz = z - 260;
    int32_t lake_d2 = ldx * ldx + (ldz * ldz * 2) / 3;
    if (lake_d2 < 380) h -= ((380 - lake_d2) * 11) / 380;

    int32_t mdx = x - 250, mdz = z - 245;
    int32_t mead_d2 = mdx * mdx + mdz * mdz;
    if (mead_d2 < 240) {
        int32_t blend = 240 - mead_d2;
        h = (h * (240 - blend) + 21 * blend) / 240;
    }

    int32_t rdx = x - 284, rdz = z - 252;
    int32_t ridge_d2 = rdx * rdx + (rdz * rdz * 3) / 4;
    if (ridge_d2 < 520) h += ((520 - ridge_d2) * 17) / 520;

    int32_t pdx = x - 278, pdz = z - 318;
    int32_t peak_d2 = (pdx * pdx) / 3 + pdz * pdz;
    if (peak_d2 < 1100) h += ((1100 - peak_d2) * 24) / 1100;

    int32_t p2dx = x - 216, p2dz = z - 306;
    int32_t p2_d2 = p2dx * p2dx + p2dz * p2dz;
    if (p2_d2 < 680) h += ((680 - p2_d2) * 21) / 680;

    int32_t cdx = x - 222, cdz = z - 220;
    int32_t cam_d2 = cdx * cdx + cdz * cdz;
    if (cam_d2 < 260) {
        int32_t cap = 22 + (cam_d2 / 36);
        if (h > cap) h = cap;
    }

    if (h < 4) h = 4;
    if (h > 52) h = 52;
    return h;
}

// Realistic 16-byte OOP Block struct (typical C++ voxel engine storing metadata alongside block)
struct Block {
    uint8_t id = BLK_AIR;
    uint8_t sky = 0;
    uint8_t block_light = 0;
    uint8_t flags = 0;
    float hardness = 1.0f;
    uint32_t meta0 = 0;
    uint32_t meta1 = 0;
};

struct MeshQuad {
    uint64_t desc;
    float x, y, z, w, h;
    uint32_t color;
};

struct Pos3 {
    uint8_t lx, y, lz;
};

struct Chunk {
    int cx, cz;
    std::vector<Block> voxels;        // 16,384 * 16B = 256 KiB heap block per chunk!
    std::vector<uint8_t> next_light;  // scratch light for double-buffered parity
    std::vector<uint64_t> mesh_quads; // compact 64-bit packed MeshQuad descriptors
    uint64_t mesh_hash = 0xcbf29ce484222325ULL;

    Chunk(int x, int z) : cx(x), cz(z), voxels(CHUNK_VOL), next_light(CHUNK_VOL, 0) {}

    inline int lidx(int lx, int y, int lz) const { return (y << 8) | (lz << 4) | lx; }
};

struct BlastEvent {
    int cx, cy, cz, radius;
};

// Realistic Polymorphic 160-byte OOP Mob (virtual tick() + 32B hot + 128B cold gameplay fields)
struct Mob {
    float px = 0, py = 0, pz = 0;
    float vx = 0, vy = 0, vz = 0;
    float hp = 20.0f;
    uint32_t flags = 0;
    uint64_t cold[16] = {};
    virtual ~Mob() = default;
    virtual void tick(uint32_t id, const std::vector<uint8_t> &heightmap, const std::vector<BlastEvent> &blasts, int frame) {
        const float dt = 0.03125f;
        for (const auto &b : blasts) {
            float dx = px - ((float)b.cx + 0.5f);
            float dy = py - ((float)b.cy + 0.5f);
            float dz = pz - ((float)b.cz + 0.5f);
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < 324.0f && d2 > 0.0625f) {
                float d = std::sqrt(d2);
                float inv_d = 1.0f / d;
                float push = (18.0f - d) * 0.65f;
                vx += dx * inv_d * push;
                vy += 4.5f + push * 0.5f;
                vz += dz * inv_d * push;
                float nhp = hp - push * 0.4f;
                hp = (nhp > 1.0f) ? nhp : 1.0f;
            }
        }
        uint32_t steer_h = mix32(id ^ ((uint32_t)frame * 0x9e3779b9u) ^ flags);
        float ax = ((float)(steer_h & 255u) - 127.5f) * 0.025f;
        float az = ((float)((steer_h >> 8) & 255u) - 127.5f) * 0.025f;

        for (int sub = 0; sub < 4; ++sub) {
            vx = (vx + ax * dt) * 0.96875f;
            vz = (vz + az * dt) * 0.96875f;
            vy -= 18.0f * dt;
            px += vx * dt;
            pz += vz * dt;
            py += vy * dt;

            if (px < 4.0f) { px = 4.0f; vx = -vx * 0.5f; }
            else if (px > 507.0f) { px = 507.0f; vx = -vx * 0.5f; }
            if (pz < 4.0f) { pz = 4.0f; vz = -vz * 0.5f; }
            else if (pz > 507.0f) { pz = 507.0f; vz = -vz * 0.5f; }

            int ix = std::clamp((int)px, 0, WX - 1);
            int iz = std::clamp((int)pz, 0, WZ - 1);
            float gy = (float)heightmap[iz * WX + ix] + 1.0f;
            if (py < gy) {
                py = gy;
                vy = (vy < -0.5f) ? (-vy * 0.25f) : 0.0f;
                if (((steer_h >> 16) & 63u) == 0u) vy = 4.5f;
            }
            if (py > 61.0f) { py = 61.0f; vy = 0.0f; }
        }
    }
};

struct CreeperMob final : Mob {};
struct SheepMob final : Mob {};
struct PigMob final : Mob {};
struct ExplorerMob final : Mob {};

struct OopWorld {
    std::unordered_map<uint64_t, std::unique_ptr<Chunk>> chunks;
    std::vector<uint8_t> heightmap;
    std::vector<std::unique_ptr<Mob>> mobs;

    OopWorld() : heightmap(WX * WZ, 0) {
        chunks.reserve(N_CHUNKS * 2);
        for (int cz = 0; cz < CZ; ++cz) {
            for (int cx = 0; cx < CX; ++cx) {
                chunks[chunk_key(cx, cz)] = std::make_unique<Chunk>(cx, cz);
            }
        }
    }

    static inline uint64_t chunk_key(int cx, int cz) {
        return ((uint64_t)(uint32_t)cz << 32) | (uint64_t)(uint32_t)cx;
    }

    inline Chunk *get_chunk(int cx, int cz) {
        if (cx < 0 || cx >= CX || cz < 0 || cz >= CZ) return nullptr;
        auto it = chunks.find(chunk_key(cx, cz));
        return (it != chunks.end()) ? it->second.get() : nullptr;
    }

    inline uint8_t get_block(int wx, int y, int wz) {
        if (wx < 0 || wx >= WX || y < 0 || y >= WY || wz < 0 || wz >= WZ) return BLK_AIR;
        Chunk *c = get_chunk(wx >> 4, wz >> 4);
        return c->voxels[c->lidx(wx & 15, y, wz & 15)].id;
    }

    inline uint8_t get_packed_light(int wx, int y, int wz) {
        if (wx < 0 || wx >= WX || y < 0 || y >= WY || wz < 0 || wz >= WZ) return 0xF0;
        Chunk *c = get_chunk(wx >> 4, wz >> 4);
        const Block &b = c->voxels[c->lidx(wx & 15, y, wz & 15)];
        return (uint8_t)((b.sky << 4) | (b.block_light & 0x0F));
    }

    inline void set_block(int wx, int y, int wz, uint8_t id) {
        if (wx < 0 || wx >= WX || y < 0 || y >= WY || wz < 0 || wz >= WZ) return;
        Chunk *c = get_chunk(wx >> 4, wz >> 4);
        c->voxels[c->lidx(wx & 15, y, wz & 15)].id = id;
    }

    void recompute_heightmap_chunk(int cx, int cz) {
        Chunk *c = get_chunk(cx, cz);
        for (int lz = 0; lz < CD; ++lz) {
            int wz = cz * CD + lz;
            for (int lx = 0; lx < CW; ++lx) {
                int wx = cx * CW + lx;
                uint8_t top = 0;
                for (int y = CH - 1; y >= 0; --y) {
                    if (is_walkable_ground(c->voxels[c->lidx(lx, y, lz)].id)) {
                        top = (uint8_t)y;
                        break;
                    }
                }
                heightmap[wz * WX + wx] = top;
            }
        }
    }

    void generate() {
        for (int cz = 0; cz < CZ; ++cz) {
            for (int cx = 0; cx < CX; ++cx) {
                Chunk *c = get_chunk(cx, cz);
                for (int lz = 0; lz < CD; ++lz) {
                    int wz = cz * CD + lz;
                    for (int lx = 0; lx < CW; ++lx) {
                        int wx = cx * CW + lx;
                        int h = terrain_height(wx, wz);
                        int rn = value_noise_2d(wx, wz, 3, 707);
                        int snow_th = 37 + (rn >> 8);
                        int stone_th = 29 + (rn >> 7);
                        for (int y = 0; y < CH; ++y) {
                            uint8_t blk;
                            if (y <= 1) blk = BLK_BEDROCK;
                            else if (y < std::max(0, h - 3)) blk = BLK_STONE;
                            else if (y < h) blk = (h <= SEA_LEVEL + 1) ? BLK_SAND : (h >= snow_th ? BLK_STONE : BLK_DIRT);
                            else if (y == h) {
                                if (h <= SEA_LEVEL + 1) blk = BLK_SAND;
                                else if (h >= snow_th) blk = BLK_SNOW;
                                else if (h >= stone_th) blk = BLK_STONE;
                                else blk = BLK_GRASS;
                            } else if (y <= SEA_LEVEL) blk = BLK_WATER;
                            else blk = BLK_AIR;
                            c->voxels[c->lidx(lx, y, lz)].id = blk;
                        }
                    }
                }
            }
        }

        // Lava waterfall & glowing cove (exact parity with AFTER!)
        for (int z = 240; z <= 262; ++z) {
            for (int x = 264; x <= 292; ++x) {
                int h = terrain_height(x, z);
                int bdx = x - 269, bdz = z - 247;
                int bd2 = bdx * bdx + bdz * bdz;
                if (bd2 <= 18) {
                    int basin_y = 20;
                    set_block(x, basin_y - 1, z, BLK_SCORCHED);
                    set_block(x, basin_y, z, (bd2 <= 12) ? BLK_LAVA : BLK_SCORCHED);
                    for (int ay = basin_y + 1; ay <= std::min(h + 5, 60); ++ay) set_block(x, ay, z, BLK_AIR);
                }
                int path_z = 247 + ((x - 268) * 6) / 18;
                int dist_ch = std::abs(z - path_z);
                if (x >= 268 && x <= 288 && dist_ch <= 2) {
                    int ly = std::max(h - 1, 20);
                    int h_down = terrain_height(x - 1, z);
                    int low_y = (x <= 272) ? 20 : std::min(std::max(h_down - 1, 20), ly);
                    if (dist_ch <= 1) {
                        for (int vy = low_y; vy <= ly; ++vy) set_block(x, vy, z, BLK_LAVA);
                        set_block(x, low_y - 1, z, BLK_SCORCHED);
                        for (int ay = ly + 1; ay <= std::min(h + 4, 60); ++ay) set_block(x, ay, z, BLK_AIR);
                    } else if (bd2 > 18) {
                        for (int vy = low_y; vy <= ly; ++vy) set_block(x, vy, z, BLK_SCORCHED);
                        set_block(x, ly + 1, z, BLK_STONE);
                    }
                }
            }
        }

        for (int cz = 2; cz < CZ - 2; ++cz) {
            for (int cx = 2; cx < CX - 2; ++cx) {
                if (cx >= 14 && cx <= 18 && cz >= 14 && cz <= 18) continue;
                uint32_t h = mix32(((uint32_t)cz << 8) ^ (uint32_t)cx ^ 0x55AA1234u);
                if ((h & 7u) == 0u) {
                    int gx = cx * CW + 4 + (int)((h >> 4) & 7u);
                    int gz = cz * CD + 4 + (int)((h >> 8) & 7u);
                    int gy = terrain_height(gx, gz);
                    if (gy > SEA_LEVEL + 2) {
                        for (int dz = -1; dz <= 1; ++dz)
                            for (int dx = -1; dx <= 1; ++dx) {
                                set_block(gx + dx, gy, gz + dz, BLK_LAVA);
                                set_block(gx + dx, gy + 1, gz + dz, BLK_AIR);
                            }
                    }
                }
            }
        }

        // Oak trees
        for (int gz = 10; gz < WZ - 10; gz += 6) {
            for (int gx = 10; gx < WX - 10; gx += 6) {
                uint32_t h = mix32(((uint32_t)gx * 73856093u) ^ ((uint32_t)gz * 19349663u));
                if ((h & 3u) != 0u) continue;
                int wx = gx + (int)((h >> 4) & 3u);
                int wz = gz + (int)((h >> 8) & 3u);
                if (wx >= 214 && wx <= 242 && wz >= 214 && wz <= 242) continue;
                if (wx >= 238 && wx <= 264 && wz >= 232 && wz <= 248) continue;
                if (wx >= 264 && wx <= 290 && wz >= 238 && wz <= 262) continue;
                if (wx >= 264 && wx <= 276 && wz >= 262 && wz <= 274) continue;
                if (wx >= 222 && wx <= 265 && wz >= 260 && wz <= 266) continue;
                int sy = terrain_height(wx, wz);
                if (sy <= SEA_LEVEL + 1 || sy >= 35) continue;
                if (get_block(wx, sy, wz) != BLK_GRASS) continue;
                int trunk_h = 4 + (int)((h >> 12) % 3u);
                for (int ty = 1; ty <= trunk_h; ++ty) set_block(wx, sy + ty, wz, BLK_OAK_LOG);
                int top = sy + trunk_h;
                for (int dy = -1; dy <= 2; ++dy) {
                    int r = (dy <= 0) ? 2 : 1;
                    for (int dz = -r; dz <= r; ++dz) {
                        for (int dx = -r; dx <= r; ++dx) {
                            if (dy == 2 && std::abs(dx) == 1 && std::abs(dz) == 1) continue;
                            if (dy <= 0 && std::abs(dx) == 2 && std::abs(dz) == 2 && ((dx + dz + dy) & 1) == 0) continue;
                            if (get_block(wx + dx, top + dy, wz + dz) == BLK_AIR)
                                set_block(wx + dx, top + dy, wz + dz, BLK_LEAVES);
                        }
                    }
                }
            }
        }

        // Bridge (anchored cleanly to dry west x=224 and dry east x=263 shores with pilings!)
        for (int x = 224; x <= 263; ++x) {
            for (int z = 262; z <= 264; ++z) {
                set_block(x, SEA_LEVEL + 1, z, BLK_OAK_LOG);
                set_block(x, SEA_LEVEL + 2, z, BLK_AIR);
                set_block(x, SEA_LEVEL + 3, z, BLK_AIR);
            }
            if (x == 226 || x == 234 || x == 242 || x == 250 || x == 258) {
                for (int pz : {262, 264}) {
                    int bed = terrain_height(x, pz);
                    for (int py = bed; py <= SEA_LEVEL; ++py) set_block(x, py, pz, BLK_OAK_LOG);
                }
                set_block(x, SEA_LEVEL + 2, 262, BLK_STONE);
                set_block(x, SEA_LEVEL + 3, 262, BLK_TORCH);
                set_block(x, SEA_LEVEL + 2, 264, BLK_STONE);
                set_block(x, SEA_LEVEL + 3, 264, BLK_TORCH);
            }
        }

        // Cobblestone Watchtower on dry east headland (270, 268) with solid foundation!
        int tw_x = 270, tw_z = 268, tw_y = terrain_height(tw_x, tw_z);
        for (int dz = -2; dz <= 2; ++dz) {
            for (int dx = -2; dx <= 2; ++dx) {
                int gh = terrain_height(tw_x + dx, tw_z + dz);
                for (int fy = gh; fy < tw_y; ++fy) set_block(tw_x + dx, fy, tw_z + dz, BLK_STONE);
            }
        }
        for (int dy = 0; dy <= 9; ++dy) {
            for (int dz = -2; dz <= 2; ++dz) {
                for (int dx = -2; dx <= 2; ++dx) {
                    bool edge = std::abs(dx) == 2 || std::abs(dz) == 2;
                    bool corner = std::abs(dx) == 2 && std::abs(dz) == 2;
                    if (dy == 0) set_block(tw_x + dx, tw_y + dy, tw_z + dz, BLK_STONE);
                    else if (corner && dy <= 8) set_block(tw_x + dx, tw_y + dy, tw_z + dz, BLK_OAK_LOG);
                    else if (edge && (dy < 9 || ((dx + dz) & 1) == 0)) {
                        bool win = (dy == 4 || dy == 5) && (dx == 0 || dz == 0);
                        set_block(tw_x + dx, tw_y + dy, tw_z + dz, win ? BLK_AIR : BLK_STONE);
                    } else if (dy == 8) set_block(tw_x + dx, tw_y + dy, tw_z + dz, BLK_OAK_LOG);
                    else set_block(tw_x + dx, tw_y + dy, tw_z + dz, BLK_AIR);
                }
            }
        }
        const int tc[4][2] = {{-2,-2},{2,-2},{-2,2},{2,2}};
        for (auto &p : tc) set_block(tw_x + p[0], tw_y + 10, tw_z + p[1], BLK_TORCH);
        set_block(tw_x, tw_y + 4, tw_z, BLK_TORCH);

        const int tposts[14][2] = {
            {234,232},{240,234},{246,235},{254,235},{261,238},
            {262,248},{260,260},{254,268},{234,248},{230,256},
            {244,254},{256,256},{266,264},{229,236}
        };
        for (auto &p : tposts) {
            int py = terrain_height(p[0], p[1]);
            if (py > SEA_LEVEL) {
                set_block(p[0], py + 1, p[1], BLK_OAK_LOG);
                set_block(p[0], py + 2, p[1], BLK_TORCH);
            }
        }
        const int cairn[3][2] = {{229,230},{230,230},{229,231}};
        for (auto &p : cairn) set_block(p[0], terrain_height(p[0], p[1]) + 1, p[1], BLK_STONE);

        // Hero TNT crates strictly inland on dry meadow (center (254, 239), 12+ blocks from lake)
        const int htnt[17][2] = {
            {254,239},{255,239},{254,240},{256,240},{253,241},
            {245,238},{246,238},{245,239},
            {260,239},{261,239},{260,240},
            {247,243},{248,243},
            {258,244},{259,244},
            {240,236},{241,236}
        };
        for (auto &p : htnt) {
            int tx = p[0], tz = p[1];
            int ty = terrain_height(tx, tz);
            set_block(tx, ty + 1, tz, BLK_TNT);
            if ((tx == 245 && tz == 238) || (tx == 260 && tz == 239) || (tx == 258 && tz == 244) || (tx == 240 && tz == 236))
                set_block(tx, ty + 2, tz, BLK_TNT);
        }

        for (int wave = 0; wave < 16; ++wave) {
            int wx = 128 + ((wave * 37) % 256);
            int wz = 128 + ((wave * 53 + 29) % 256);
            int wy = terrain_height(wx, wz);
            if (wy > SEA_LEVEL + 1) {
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dx = -1; dx <= 1; ++dx)
                        set_block(wx + dx, wy + 1, wz + dz, BLK_TNT);
            }
        }

        for (int cz = 0; cz < CZ; ++cz)
            for (int cx = 0; cx < CX; ++cx)
                recompute_heightmap_chunk(cx, cz);

        // Polymorphic heap-scattered 32,768 OOP Mobs (interleaved allocations!)
        mobs.reserve(N_MOBS);
        for (int i = 0; i < N_MOBS; ++i) {
            uint32_t h0 = mix32((uint32_t)i + 17u);
            uint32_t h1 = mix32((uint32_t)i + 100017u);
            uint32_t h2 = mix32((uint32_t)i + 200017u);
            std::unique_ptr<Mob> m;
            switch (h2 & 3u) {
                case 0: m = std::make_unique<CreeperMob>(); break;
                case 1: m = std::make_unique<SheepMob>(); break;
                case 2: m = std::make_unique<PigMob>(); break;
                default: m = std::make_unique<ExplorerMob>(); break;
            }
            float mx, mz;
            if (i < 1024) {
                mx = 228.0f + ((float)(h0 & 65535u) / 65536.0f) * 52.0f;
                mz = 230.0f + ((float)((h0 >> 16) & 65535u) / 65536.0f) * 52.0f;
            } else {
                mx = 8.0f + ((float)(h0 & 65535u) / 65536.0f) * 496.0f;
                mz = 8.0f + ((float)((h0 >> 16) & 65535u) / 65536.0f) * 496.0f;
            }
            int ix = std::clamp((int)mx, 0, WX - 1);
            int iz = std::clamp((int)mz, 0, WZ - 1);
            int gy = heightmap[iz * WX + ix];
            if (i < 1024 && gy <= SEA_LEVEL) {
                mx = 248.0f + ((float)(h1 & 255u) / 255.0f) * 20.0f;
                mz = 232.0f + ((float)((h1 >> 8) & 255u) / 255.0f) * 18.0f;
                ix = std::clamp((int)mx, 0, WX - 1);
                iz = std::clamp((int)mz, 0, WZ - 1);
                gy = heightmap[iz * WX + ix];
            }
            m->px = mx;
            m->py = (float)gy + 1.0f;
            m->pz = mz;
            m->vx = ((float)(h1 & 1023u) - 512.0f) * 0.008f;
            m->vy = 0.0f;
            m->vz = ((float)((h1 >> 10) & 1023u) - 512.0f) * 0.008f;
            m->hp = 20.0f;
            m->flags = h2;
            uint64_t i64v = (uint64_t)i;
            for (int k = 0; k < 16; ++k) m->cold[k] = i64v * (uint64_t)(k + 3) + (uint64_t)(1000 + k);
            mobs.push_back(std::move(m));
        }
    }

    // Single-threaded OOP 3D BFS skylight + blocklight with 100% SYMMETRIC pruned BFS seeding!
    void relight_chunks_oop(const std::vector<int> &dirty_cids) {
        for (int cid : dirty_cids) {
            int cx = cid & 31, cz = cid >> 5;
            Chunk *c = get_chunk(cx, cz);
            std::vector<uint8_t> sky(CHUNK_VOL, 0);
            std::vector<uint8_t> blk(CHUNK_VOL, 0);
            std::vector<uint16_t> sky_q(CHUNK_VOL);
            std::vector<uint16_t> blk_q(CHUNK_VOL);
            size_t sh = 0, st = 0, bh = 0, bt = 0;
            int max_non_air_y = 0;

            for (int lz = 0; lz < CD; ++lz) {
                for (int lx = 0; lx < CW; ++lx) {
                    uint8_t s_val = 15;
                    bool seen_non_air = false;
                    for (int y = CH - 1; y >= 0; --y) {
                        int li = c->lidx(lx, y, lz);
                        uint8_t b = c->voxels[li].id;
                        if (b != BLK_AIR && !seen_non_air) {
                            seen_non_air = true;
                            if (y > max_non_air_y) max_non_air_y = y;
                        }
                        uint8_t att = light_atten(b);
                        if (att >= 16) {
                            s_val = 0;
                        } else {
                            if (att > 1) s_val = (s_val > att - 1) ? (uint8_t)(s_val - (att - 1)) : 0;
                            sky[li] = s_val;
                        }
                        uint8_t em = block_emissive(b);
                        if (em > 0) {
                            blk[li] = em;
                            if (bt - bh < CHUNK_VOL) blk_q[bt++ & (CHUNK_VOL - 1)] = (uint16_t)li;
                        }
                    }
                }
            }

            // Symmetric pruned skylight seeding (exact match with Node.js & Phase!)
            int seed_lim = std::min(max_non_air_y + 1, CH - 1);
            for (int y = 0; y <= seed_lim; ++y) {
                int yoff = y << 8;
                for (int lz = 0; lz < CD; ++lz) {
                    int zoff = yoff | (lz << 4);
                    for (int lx = 0; lx < CW; ++lx) {
                        int li = zoff | lx;
                        uint8_t lv = sky[li];
                        if (lv <= 1) continue;
                        if ((lx > 0 && sky[li - 1] + 1 < lv) || (lx < 15 && sky[li + 1] + 1 < lv) ||
                            (lz > 0 && sky[li - 16] + 1 < lv) || (lz < 15 && sky[li + 16] + 1 < lv) ||
                            (y > 0 && sky[li - 256] + 1 < lv) || (y + 1 < CH && sky[li + 256] + 1 < lv)) {
                            if (st - sh < CHUNK_VOL) sky_q[st++ & (CHUNK_VOL - 1)] = (uint16_t)li;
                        }
                    }
                }
            }

            // Border halo exchange via unordered_map chunk lookup
            auto seed_border = [&](Chunk *nc, int nlx, int nlz, int lx, int lz, int y) {
                if (!nc) return;
                int li = c->lidx(lx, y, lz);
                uint8_t att = light_atten(c->voxels[li].id);
                if (att >= 16) return;
                const Block &nb = nc->voxels[nc->lidx(nlx, y, nlz)];
                uint8_t ns = (nb.sky > att) ? (uint8_t)(nb.sky - att) : 0;
                uint8_t nbl = (nb.block_light > att) ? (uint8_t)(nb.block_light - att) : 0;
                if (ns > sky[li]) { sky[li] = ns; if (st - sh < CHUNK_VOL) sky_q[st++ & (CHUNK_VOL - 1)] = (uint16_t)li; }
                if (nbl > blk[li]) { blk[li] = nbl; if (bt - bh < CHUNK_VOL) blk_q[bt++ & (CHUNK_VOL - 1)] = (uint16_t)li; }
            };
            if (Chunk *nl = get_chunk(cx - 1, cz))
                for (int y = 0; y < CH; ++y) for (int lz = 0; lz < CD; ++lz) seed_border(nl, 15, lz, 0, lz, y);
            if (Chunk *nr = get_chunk(cx + 1, cz))
                for (int y = 0; y < CH; ++y) for (int lz = 0; lz < CD; ++lz) seed_border(nr, 0, lz, 15, lz, y);
            if (Chunk *nb = get_chunk(cx, cz - 1))
                for (int y = 0; y < CH; ++y) for (int lx = 0; lx < CW; ++lx) seed_border(nb, lx, 15, lx, 0, y);
            if (Chunk *nf = get_chunk(cx, cz + 1))
                for (int y = 0; y < CH; ++y) for (int lx = 0; lx < CW; ++lx) seed_border(nf, lx, 0, lx, 15, y);

            while (sh != st) {
                int cur = sky_q[sh++ & (CHUNK_VOL - 1)];
                uint8_t lv = sky[cur];
                if (lv <= 1) continue;
                int lx = cur & 15, lz = (cur >> 4) & 15, y = cur >> 8;
                auto try_sky = [&](int ni) {
                    uint8_t att = light_atten(c->voxels[ni].id);
                    if (att < 16 && lv > att && lv - att > sky[ni]) {
                        sky[ni] = (uint8_t)(lv - att);
                        if (st - sh < CHUNK_VOL) sky_q[st++ & (CHUNK_VOL - 1)] = (uint16_t)ni;
                    }
                };
                if (lx > 0) try_sky(cur - 1);
                if (lx < 15) try_sky(cur + 1);
                if (lz > 0) try_sky(cur - 16);
                if (lz < 15) try_sky(cur + 16);
                if (y > 0) try_sky(cur - 256);
                if (y + 1 < CH) try_sky(cur + 256);
            }
            while (bh != bt) {
                int cur = blk_q[bh++ & (CHUNK_VOL - 1)];
                uint8_t lv = blk[cur];
                if (lv <= 1) continue;
                int lx = cur & 15, lz = (cur >> 4) & 15, y = cur >> 8;
                auto try_blk = [&](int ni) {
                    uint8_t att = light_atten(c->voxels[ni].id);
                    if (att < 16 && lv > att && lv - att > blk[ni]) {
                        blk[ni] = (uint8_t)(lv - att);
                        if (bt - bh < CHUNK_VOL) blk_q[bt++ & (CHUNK_VOL - 1)] = (uint16_t)ni;
                    }
                };
                if (lx > 0) try_blk(cur - 1);
                if (lx < 15) try_blk(cur + 1);
                if (lz > 0) try_blk(cur - 16);
                if (lz < 15) try_blk(cur + 16);
                if (y > 0) try_blk(cur - 256);
                if (y + 1 < CH) try_blk(cur + 256);
            }

            for (int i = 0; i < CHUNK_VOL; ++i)
                c->next_light[i] = (uint8_t)((sky[i] << 4) | (blk[i] & 0x0F));
        }

        // Commit double-buffered light pass
        for (int cid : dirty_cids) {
            Chunk *c = get_chunk(cid & 31, cid >> 5);
            for (int i = 0; i < CHUNK_VOL; ++i) {
                c->voxels[i].sky = c->next_light[i] >> 4;
                c->voxels[i].block_light = c->next_light[i] & 0x0F;
            }
        }
    }

    // Single-threaded OOP Greedy Chunk Mesher with 100% SYMMETRIC interior local lookup & packed u64 quads!
    void remesh_chunks_oop(const std::vector<int> &dirty_cids) {
        std::vector<uint16_t> mask_y(256, 0);
        std::vector<uint16_t> mask_side(16 * 64, 0);
        for (int cid : dirty_cids) {
            int cx = cid & 31, cz = cid >> 5;
            int bx0 = cx * CW, bz0 = cz * CD;
            Chunk *c = get_chunk(cx, cz);
            std::vector<uint64_t> quads;
            quads.reserve(512);
            uint64_t hash = 0xcbf29ce484222325ULL;

            for (int face = 0; face < 2; ++face) {
                for (int y = 0; y < CH; ++y) {
                    int rb = y << 8;
                    bool any = false;
                    for (int i2 = 0; i2 < 256; ++i2) {
                        uint8_t b = c->voxels[rb | i2].id;
                        uint16_t key = 0;
                        if (b != BLK_AIR) {
                            uint8_t nb = BLK_AIR;
                            uint8_t nl = 0xF0;
                            if (face == 0) {
                                if (y + 1 < CH) {
                                    const Block &nv = c->voxels[((y + 1) << 8) | i2];
                                    nb = nv.id;
                                    nl = (uint8_t)((nv.sky << 4) | (nv.block_light & 0x0F));
                                }
                            } else if (y > 0) {
                                const Block &nv = c->voxels[((y - 1) << 8) | i2];
                                nb = nv.id;
                                nl = (uint8_t)((nv.sky << 4) | (nv.block_light & 0x0F));
                            }
                            bool vis = (b == BLK_WATER) ? (nb == BLK_AIR) : !is_opaque(nb);
                            if (vis) {
                                key = (uint16_t)(((uint16_t)b << 8) | nl);
                                any = true;
                            }
                        }
                        mask_y[i2] = key;
                    }
                    if (!any) continue;
                    for (int v = 0; v < 16; ++v) {
                        for (int u = 0; u < 16; ) {
                            uint16_t k = mask_y[(v << 4) | u];
                            if (k == 0) { ++u; continue; }
                            int w = 1;
                            while (u + w < 16 && mask_y[(v << 4) | (u + w)] == k) ++w;
                            int h = 1;
                            while (v + h < 16) {
                                bool ok = true;
                                for (int du = 0; du < w; ++du)
                                    if (mask_y[((v + h) << 4) | (u + du)] != k) { ok = false; break; }
                                if (!ok) break;
                                ++h;
                            }
                            for (int dv = 0; dv < h; ++dv)
                                for (int du = 0; du < w; ++du) mask_y[((v + dv) << 4) | (u + du)] = 0;
                            uint64_t desc = ((uint64_t)face << 48) | ((uint64_t)k << 32) | ((uint64_t)y << 24) |
                                            ((uint64_t)u << 18) | ((uint64_t)v << 12) | ((uint64_t)w << 6) | (uint64_t)h;
                            hash = fnv1a_u64(hash, desc);
                            quads.push_back(desc);
                            u += w;
                        }
                    }
                }
            }

            for (int face = 2; face < 6; ++face) {
                for (int slice = 0; slice < 16; ++slice) {
                    bool is_border = (face == 2 && slice == 15) || (face == 3 && slice == 0) ||
                                     (face == 4 && slice == 15) || (face == 5 && slice == 0);
                    bool any = false;
                    for (int y = 0; y < CH; ++y) {
                        int yo = y << 8;
                        for (int u = 0; u < 16; ++u) {
                            int lx = (face <= 3) ? slice : u;
                            int lz = (face <= 3) ? u : slice;
                            int li = yo | (lz << 4) | lx;
                            uint8_t b = c->voxels[li].id;
                            uint16_t key = 0;
                            if (b != BLK_AIR) {
                                uint8_t nb, nl;
                                if (!is_border) {
                                    int ni = (face == 2) ? (li + 1) : (face == 3 ? (li - 1) : (face == 4 ? (li + 16) : (li - 16)));
                                    const Block &nv = c->voxels[ni];
                                    nb = nv.id;
                                    nl = (uint8_t)((nv.sky << 4) | (nv.block_light & 0x0F));
                                } else {
                                    int dx = (face == 2) ? 1 : (face == 3 ? -1 : 0);
                                    int dz = (face == 4) ? 1 : (face == 5 ? -1 : 0);
                                    nb = get_block(bx0 + lx + dx, y, bz0 + lz + dz);
                                    nl = get_packed_light(bx0 + lx + dx, y, bz0 + lz + dz);
                                }
                                bool vis = (b == BLK_WATER) ? (nb == BLK_AIR) : !is_opaque(nb);
                                if (vis) {
                                    key = (uint16_t)(((uint16_t)b << 8) | nl);
                                    any = true;
                                }
                            }
                            mask_side[(y << 4) | u] = key;
                        }
                    }
                    if (!any) continue;
                    for (int y = 0; y < CH; ++y) {
                        for (int u = 0; u < 16; ) {
                            uint16_t k = mask_side[(y << 4) | u];
                            if (k == 0) { ++u; continue; }
                            int w = 1;
                            while (u + w < 16 && mask_side[(y << 4) | (u + w)] == k) ++w;
                            int h = 1;
                            while (y + h < CH) {
                                bool ok = true;
                                for (int du = 0; du < w; ++du)
                                    if (mask_side[((y + h) << 4) | (u + du)] != k) { ok = false; break; }
                                if (!ok) break;
                                ++h;
                            }
                            for (int dy = 0; dy < h; ++dy)
                                for (int du = 0; du < w; ++du) mask_side[((y + dy) << 4) | (u + du)] = 0;
                            uint64_t desc = ((uint64_t)face << 48) | ((uint64_t)k << 32) | ((uint64_t)slice << 24) |
                                            ((uint64_t)u << 18) | ((uint64_t)y << 12) | ((uint64_t)w << 6) | (uint64_t)h;
                            hash = fnv1a_u64(hash, desc);
                            quads.push_back(desc);
                            u += w;
                        }
                    }
                }
            }

            c->mesh_quads = std::move(quads);
            c->mesh_hash = hash;
        }
    }

    std::vector<BlastEvent> detonate_tnt_cluster(int cx0, int cy0, int cz0, int radius, bool dirty_flags[N_CHUNKS]) {
        std::vector<BlastEvent> queue = {{cx0, cy0, cz0, radius}};
        std::vector<BlastEvent> executed;
        size_t qi = 0;
        while (qi < queue.size() && executed.size() < 12) {
            BlastEvent ev = queue[qi++];
            int r = ev.radius, r2 = r * r, r2s = (r + 1) * (r + 1);
            for (int dy = -r; dy <= r; ++dy) {
                int y = ev.cy + dy;
                if (y <= 1 || y >= WY - 1) continue;
                for (int dz = -(r + 1); dz <= r + 1; ++dz) {
                    int wz = ev.cz + dz;
                    if (wz < 1 || wz >= WZ - 1) continue;
                    for (int dx = -(r + 1); dx <= r + 1; ++dx) {
                        int wx = ev.cx + dx;
                        if (wx < 1 || wx >= WX - 1) continue;
                        int d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 > r2s) continue;
                        uint8_t b = get_block(wx, y, wz);
                        if (b == BLK_BEDROCK) continue;
                        if (b == BLK_TNT && d2 <= r2 && (dx || dy || dz) && queue.size() < 12)
                            queue.push_back({wx, y, wz, std::max(r - 1, 3)});
                        if (d2 <= r2) {
                            if (b != BLK_AIR) {
                                uint8_t nb = (dy <= -r + 2 && (dx * dx + dz * dz) <= 3 && y <= 17) ? BLK_LAVA : BLK_AIR;
                                set_block(wx, y, wz, nb);
                                dirty_flags[((wz >> 4) << 5) | (wx >> 4)] = true;
                            }
                        } else if (is_opaque(b) && b != BLK_TNT && b != BLK_LAVA) {
                            set_block(wx, y, wz, BLK_SCORCHED);
                            dirty_flags[((wz >> 4) << 5) | (wx >> 4)] = true;
                        }
                    }
                }
            }
            executed.push_back(ev);
        }

        bool orig[N_CHUNKS];
        std::memcpy(orig, dirty_flags, sizeof(orig));
        for (int cid = 0; cid < N_CHUNKS; ++cid) {
            if (!orig[cid]) continue;
            int cx = cid & 31, cz = cid >> 5;
            recompute_heightmap_chunk(cx, cz);
            for (int dz = -1; dz <= 1; ++dz)
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx, nz = cz + dz;
                    if (nx >= 0 && nx < CX && nz >= 0 && nz < CZ)
                        dirty_flags[(nz << 5) | nx] = true;
                }
        }
        return executed;
    }
};

int main() {
    std::printf("=== PHASECRAFT BEFORE BASELINE (Honest C++20 OOP -O3 Single-Threaded) ===\n");
    using clk = std::chrono::steady_clock;
    auto t_gen0 = clk::now();
    OopWorld world;
    world.generate();

    std::vector<int> all_cids(N_CHUNKS);
    for (int i = 0; i < N_CHUNKS; ++i) all_cids[i] = i;
    world.relight_chunks_oop(all_cids);
    world.relight_chunks_oop(all_cids);
    world.remesh_chunks_oop(all_cids);
    double init_ms = std::chrono::duration<double, std::milli>(clk::now() - t_gen0).count();
    uint64_t init_quads = 0;
    for (int cid = 0; cid < N_CHUNKS; ++cid) init_quads += world.get_chunk(cid & 31, cid >> 5)->mesh_quads.size();
    std::printf("world_init_ms: %.2f | chunks: %d | init_greedy_quads: %llu\n",
                init_ms, N_CHUNKS, (unsigned long long)init_quads);

    std::vector<double> frame_ms, spike_ms, steady_ms;
    int hero_y = terrain_height(254, 239);
    size_t total_blasts = 0, total_dirty = 0;

    for (int f = 0; f < TOTAL_FRAMES; ++f) {
        auto t0 = clk::now();
        bool dirty_flags[N_CHUNKS] = {};
        std::vector<BlastEvent> blasts;

        int ring = f % 16;
        for (int k = 0; k < 16; ++k) {
            int cx = 12 + ((ring + k * 3) % 8);
            int cz = 12 + ((k * 5 + f) % 8);
            dirty_flags[(cz << 5) | cx] = true;
        }

        bool is_blast = (f % 4) == 0 && f >= 4;
        if (is_blast) {
            int wave = (f / 4) - 1;
            if (wave == 0) {
                auto evs = world.detonate_tnt_cluster(254, hero_y + 1, 239, 5, dirty_flags);
                total_blasts += evs.size();
                blasts.insert(blasts.end(), evs.begin(), evs.end());
            } else {
                int w1 = (wave - 1) % 16;
                int bx1 = 128 + ((w1 * 37) % 256), bz1 = 128 + ((w1 * 53 + 29) % 256);
                auto ev1 = world.detonate_tnt_cluster(bx1, terrain_height(bx1, bz1) + 1, bz1, 5, dirty_flags);
                total_blasts += ev1.size();
                blasts.insert(blasts.end(), ev1.begin(), ev1.end());

                int w2 = (wave + 7) % 16;
                int bx2 = 128 + ((w2 * 37) % 256), bz2 = 128 + ((w2 * 53 + 29) % 256);
                auto ev2 = world.detonate_tnt_cluster(bx2, terrain_height(bx2, bz2) + 1, bz2, 4, dirty_flags);
                total_blasts += ev2.size();
                blasts.insert(blasts.end(), ev2.begin(), ev2.end());
            }
        }

        std::vector<int> dirty_cids;
        for (int cid = 0; cid < N_CHUNKS; ++cid) if (dirty_flags[cid]) dirty_cids.push_back(cid);
        total_dirty += dirty_cids.size();

        world.relight_chunks_oop(dirty_cids);
        if (is_blast) world.relight_chunks_oop(dirty_cids);
        world.remesh_chunks_oop(dirty_cids);

        for (int i = 0; i < N_MOBS; ++i) {
            world.mobs[i]->tick((uint32_t)i, world.heightmap, blasts, f);
        }

        double dt_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (f >= WARMUP_FRAMES) {
            frame_ms.push_back(dt_ms);
            if (is_blast) spike_ms.push_back(dt_ms);
            else steady_ms.push_back(dt_ms);
        }
    }

    // Exact 5-checksum bit-exact parity receipt!
    uint64_t voxel_hash = 0xcbf29ce484222325ULL;
    uint64_t light_hash = 0xcbf29ce484222325ULL;
    uint64_t mesh_hash = 0xcbf29ce484222325ULL;
    uint64_t final_quads = 0;
    for (int cid = 0; cid < N_CHUNKS; ++cid) {
        Chunk *c = world.get_chunk(cid & 31, cid >> 5);
        for (int i = 0; i < CHUNK_VOL; i += 8) {
            uint64_t vb = 0, lb = 0;
            for (int k = 0; k < 8; ++k) {
                const Block &b = c->voxels[i + k];
                vb |= ((uint64_t)b.id) << (k * 8);
                uint8_t pl = (uint8_t)((b.sky << 4) | (b.block_light & 0x0F));
                lb |= ((uint64_t)pl) << (k * 8);
            }
            voxel_hash = fnv1a_u64(voxel_hash, vb);
            light_hash = fnv1a_u64(light_hash, lb);
        }
        mesh_hash = fnv1a_u64(mesh_hash, c->mesh_hash ^ ((uint64_t)c->mesh_quads.size() << 32));
        final_quads += c->mesh_quads.size();
    }

    uint64_t mob_hot_hash = 0xcbf29ce484222325ULL;
    uint64_t mob_cold_hash = 0xcbf29ce484222325ULL;
    for (int i = 0; i < N_MOBS; ++i) {
        const Mob *m = world.mobs[i].get();
        mob_hot_hash = fnv1a_u64(mob_hot_hash, f32_bits(m->px));
        mob_hot_hash = fnv1a_u64(mob_hot_hash, f32_bits(m->py));
        mob_hot_hash = fnv1a_u64(mob_hot_hash, f32_bits(m->pz));
        mob_hot_hash = fnv1a_u64(mob_hot_hash, f32_bits(m->vx));
        mob_hot_hash = fnv1a_u64(mob_hot_hash, f32_bits(m->vy));
        mob_hot_hash = fnv1a_u64(mob_hot_hash, f32_bits(m->vz));
        mob_hot_hash = fnv1a_u64(mob_hot_hash, f32_bits(m->hp));
        mob_cold_hash = fnv1a_u64(mob_cold_hash, m->cold[0] ^ m->cold[15]);
    }

    std::sort(frame_ms.begin(), frame_ms.end());
    std::sort(spike_ms.begin(), spike_ms.end());
    std::sort(steady_ms.begin(), steady_ms.end());
    double sum = 0.0;
    for (double x : frame_ms) sum += x;
    double mean_ms = sum / frame_ms.size();
    double p50 = frame_ms[frame_ms.size() / 2];
    double p95 = frame_ms[(frame_ms.size() * 95) / 100];
    double max_ms = frame_ms.back();
    double spike_p95 = spike_ms[(spike_ms.size() * 95) / 100];
    double steady_p50 = steady_ms[steady_ms.size() / 2];

    std::printf("mean_ms: %.3f | fps_mean: %.1f\n", mean_ms, 1000.0 / mean_ms);
    std::printf("p50_ms:  %.3f | fps_p50:  %.1f\n", p50, 1000.0 / p50);
    std::printf("p95_ms:  %.3f | max_ms:   %.3f\n", p95, max_ms);
    std::printf("steady_p50_ms: %.3f | tnt_spike_p95_ms: %.3f\n", steady_p50, spike_p95);
    std::printf("total_blasts: %zu | total_dirty_chunks: %zu | final_greedy_quads: %llu\n",
                total_blasts, total_dirty, (unsigned long long)final_quads);
    std::printf("voxel_hash:    0x%016llx\n", (unsigned long long)voxel_hash);
    std::printf("light_hash:    0x%016llx\n", (unsigned long long)light_hash);
    std::printf("mesh_hash:     0x%016llx\n", (unsigned long long)mesh_hash);
    std::printf("mob_hot_hash:  0x%016llx\n", (unsigned long long)mob_hot_hash);
    std::printf("mob_cold_hash: 0x%016llx\n", (unsigned long long)mob_cold_hash);
    return 0;
}
