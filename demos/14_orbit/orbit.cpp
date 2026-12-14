#include <chrono>
#include <cstdio>
#include <cstdint>
#include <vector>
using std::uint32_t;
using std::uint64_t;
using Clock = std::chrono::steady_clock;

int main(int argc, char**) {
    std::vector<uint32_t> buf(768 * 432);
    for (int pass = 0; pass < 6; ++pass) {
        uint64_t total = 0, hash = 0;
        for (int k = 0; k < 8; ++k) {
            double a = -0.82 + k * 0.0078125;
            auto start = Clock::now();
            for (size_t i = 0; i < buf.size(); ++i) {
                double x = (double(i % 768) - 384) / 256;
                double y = (double(i / 768) - 216) / 256;
                uint32_t n = 0;
                while (n < 192) {
                    double xx = x*x, yy = y*y;
                    if (xx + yy > 4) break;
                    y = (x+x)*y + 0.15625;
                    x = xx-yy+a;
                    ++n;
                }
                buf[i] = n;
            }
            total += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            for (size_t j = 0; j < buf.size(); ++j) hash += buf[j]*(j+1);
            if (argc > 1) for (auto v : buf) std::putchar(v);
        }
        if (argc > 1) return 0;
        std::printf("%llu\n%llu\n", (unsigned long long)total, (unsigned long long)hash);
    }
}
