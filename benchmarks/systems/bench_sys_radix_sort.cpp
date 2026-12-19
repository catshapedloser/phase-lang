#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr std::size_t kN = 2000000;
constexpr std::size_t kBuckets = 256;

void fill_xorshift32(std::vector<std::uint32_t>& arr, std::uint32_t seed) {
    std::uint32_t x = seed;
    for (std::size_t i = 0; i < kN; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        arr[i] = x;
    }
}

void radix_pass(
    const std::uint32_t* __restrict src,
    std::uint32_t* __restrict dst,
    std::array<std::uint32_t, kBuckets>& counts,
    std::uint32_t shift
) {
    counts.fill(0u);
    for (std::size_t i = 0; i < kN; ++i) {
        counts[(src[i] >> shift) & 0xffu]++;
    }
    std::uint32_t total = 0u;
    for (std::size_t b = 0; b < kBuckets; ++b) {
        std::uint32_t c = counts[b];
        counts[b] = total;
        total += c;
    }
    for (std::size_t i = 0; i < kN; ++i) {
        std::uint32_t v = src[i];
        std::uint32_t bucket = (v >> shift) & 0xffu;
        std::uint32_t pos = counts[bucket];
        counts[bucket] = pos + 1u;
        dst[pos] = v;
    }
}

int verify_sorted(const std::vector<std::uint32_t>& arr) {
    int ok = 1;
    std::uint32_t prev = arr[0];
    for (std::size_t i = 1; i < kN; ++i) {
        std::uint32_t cur = arr[i];
        if (cur < prev) {
            ok = 0;
        }
        prev = cur;
    }
    return ok;
}

std::int64_t compute_checksum(const std::vector<std::uint32_t>& arr) {
    std::int64_t chk = 0;
    for (std::size_t i = 0; i < kN; i += 1000) {
        chk = (chk * 31 + static_cast<std::int64_t>(arr[i])) & 0x7fffffff;
    }
    chk = (chk * 31 + static_cast<std::int64_t>(arr[0])) & 0x7fffffff;
    chk = (chk * 31 + static_cast<std::int64_t>(arr[kN - 1])) & 0x7fffffff;
    return chk;
}

}  // namespace

int main() {
    std::vector<std::uint32_t> src(kN);
    std::vector<std::uint32_t> dst(kN);
    std::array<std::uint32_t, kBuckets> counts{};

    fill_xorshift32(src, 0x12345678u);

    const auto t0 = std::chrono::steady_clock::now();
    radix_pass(src.data(), dst.data(), counts, 0u);
    radix_pass(dst.data(), src.data(), counts, 8u);
    radix_pass(src.data(), dst.data(), counts, 16u);
    radix_pass(dst.data(), src.data(), counts, 24u);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    const int sorted = verify_sorted(src);
    const std::int64_t chk = compute_checksum(src);
    std::printf(
        "checksum=%lld sorted=%d ms=%.3f\n",
        static_cast<long long>(chk),
        sorted,
        ms
    );
    return 0;
}
