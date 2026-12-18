#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr std::size_t N_KEYS = 2000000;
constexpr std::uint32_t SEED_U32 = 2654435769u;

void fill_xorshift32(std::uint32_t* __restrict arr, std::size_t n, std::uint32_t seed) {
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < n; ++i) {
        state ^= state << 13u;
        state ^= state >> 17u;
        state ^= state << 5u;
        arr[i] = state;
    }
}

void radix_pass(
    const std::uint32_t* __restrict src,
    std::uint32_t* __restrict dst,
    std::array<std::uint32_t, 256>& counts,
    std::size_t n,
    std::uint32_t shift
) {
    counts.fill(0u);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t bucket = (src[i] >> shift) & 255u;
        counts[bucket] += 1u;
    }
    std::uint32_t total = 0u;
    for (std::size_t b = 0; b < 256; ++b) {
        const std::uint32_t c = counts[b];
        counts[b] = total;
        total += c;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t v = src[i];
        const std::uint32_t bucket = (v >> shift) & 255u;
        const std::uint32_t pos = counts[bucket];
        counts[bucket] = pos + 1u;
        dst[pos] = v;
    }
}

std::int64_t verify_sorted(const std::uint32_t* __restrict arr, std::size_t n) {
    std::int64_t ok = 1;
    std::uint32_t prev = 0u;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t cur = arr[i];
        if (i > 0 && cur < prev) {
            ok = 0;
        }
        prev = cur;
    }
    return ok;
}

std::int64_t weighted_checksum(const std::uint32_t* __restrict arr, std::size_t n) {
    std::uint64_t acc = 0u;
    for (std::size_t i = 0; i < n; ++i) {
        acc += static_cast<std::uint64_t>(i + 1) * static_cast<std::uint64_t>(arr[i]);
    }
    return static_cast<std::int64_t>(acc);
}

}  // namespace

int main() {
    std::vector<std::uint32_t> src(N_KEYS);
    std::vector<std::uint32_t> dst(N_KEYS);
    std::array<std::uint32_t, 256> counts{};

    fill_xorshift32(src.data(), N_KEYS, SEED_U32);

    radix_pass(src.data(), dst.data(), counts, N_KEYS, 0u);
    radix_pass(dst.data(), src.data(), counts, N_KEYS, 8u);
    radix_pass(src.data(), dst.data(), counts, N_KEYS, 16u);
    radix_pass(dst.data(), src.data(), counts, N_KEYS, 24u);

    const std::int64_t sorted = verify_sorted(src.data(), N_KEYS);
    const std::int64_t checksum = weighted_checksum(src.data(), N_KEYS);

    std::printf("sorted=%lld\n%lld\n", static_cast<long long>(sorted), static_cast<long long>(checksum));
    return 0;
}
