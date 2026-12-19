#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr uint32_t kMagic = 0x43525050u;
static constexpr uint16_t kVer = 1u;

static inline uint64_t fnv1a64(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint32_t hdr_crc32(const uint8_t* p) {
    uint32_t x = 0x811c9dc5u;
    for (size_t i = 0; i < 20u; ++i) {
        x ^= static_cast<uint32_t>(p[i]);
        x *= 0x01000193u;
    }
    return x;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Vnode { uint64_t k; uint32_t s; };

int main() {
    constexpr uint32_t N = 500000u;
    std::vector<Vnode> ring;
    ring.reserve(512);
    for (uint32_t s = 0; s < 64u; ++s) {
        for (uint32_t v = 0; v < 8u; ++v) {
            ring.push_back({splitmix64((uint64_t(s) << 32) | uint64_t(v)), s});
        }
    }
    std::sort(ring.begin(), ring.end(), [](const Vnode& a, const Vnode& b) { return a.k < b.k; });

    uint8_t wire[64];
    uint8_t payload[32];
    std::vector<uint64_t> q(1024, 0);
    size_t head = 0, tail = 0;
    uint64_t fold = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t b = 0; b < 32u; ++b) payload[b] = static_cast<uint8_t>((i + b * 17u) & 0xFFu);
        uint16_t op = static_cast<uint16_t>(i & 0xFFFFu);
        uint32_t flags = 1u, plen = 32u;
        uint64_t ph = fnv1a64(payload, 32u);
        std::memcpy(wire + 0, &kMagic, 4);
        std::memcpy(wire + 4, &kVer, 2);
        std::memcpy(wire + 6, &op, 2);
        std::memcpy(wire + 8, &flags, 4);
        std::memcpy(wire + 12, &i, 4);
        std::memcpy(wire + 16, &plen, 4);
        uint32_t crc = hdr_crc32(wire);
        std::memcpy(wire + 20, &crc, 4);
        std::memcpy(wire + 24, &ph, 8);
        std::memcpy(wire + 32, payload, 32);

        uint32_t rm, rcrc, rplen;
        uint64_t rph;
        std::memcpy(&rm, wire + 0, 4);
        std::memcpy(&rplen, wire + 16, 4);
        std::memcpy(&rcrc, wire + 20, 4);
        std::memcpy(&rph, wire + 24, 8);
        if (rm != kMagic || rcrc != hdr_crc32(wire) || fnv1a64(wire + 32, rplen) != rph) return 2;

        size_t lo = 0, hi = ring.size();
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (ring[mid].k < rph) lo = mid + 1; else hi = mid;
        }
        uint32_t shard = ring[lo == ring.size() ? 0 : lo].s;
        q[head & 1023] = rph ^ static_cast<uint64_t>(shard);
        ++head;
        fold ^= q[tail & 1023];
        ++tail;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("lang=Cpp20 ms=%.3f checksum=0x%016llx frames=%u\n", ms, (unsigned long long)fold, N);
    return 0;
}
