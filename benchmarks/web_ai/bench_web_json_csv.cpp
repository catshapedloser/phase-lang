#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

static std::int64_t scan_json_csv_structural(const std::uint8_t* buf, std::size_t n) {
    std::int64_t in_str = 0;
    std::int64_t escaped = 0;
    std::int64_t structural_count = 0;
    std::int64_t line_count = 0;
    std::int64_t quote_count = 0;
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint8_t b = buf[i];
        if (in_str != 0) {
            if (escaped != 0) {
                escaped = 0;
            } else if (b == 92) {
                escaped = 1;
            } else if (b == 34) {
                in_str = 0;
                quote_count += 1;
                hash = (hash ^ (static_cast<std::uint64_t>(i) & 0xFFULL)) * 1099511628211ULL;
            }
        } else {
            if (b == 34) {
                in_str = 1;
                quote_count += 1;
            } else if (b == 123 || b == 125 || b == 91 || b == 93 || b == 58 || b == 44) {
                structural_count += 1;
                hash = (hash ^ static_cast<std::uint64_t>(b)) * 1099511628211ULL;
            } else if (b == 10) {
                line_count += 1;
                structural_count += 1;
                hash = (hash ^ 10ULL) * 1099511628211ULL;
            }
        }
    }
    return static_cast<std::int64_t>(hash & 0x3FFFFFFFULL) + structural_count + quote_count + line_count;
}

int main() {
    constexpr std::size_t n = 33554432u;
    std::vector<std::uint8_t> buf(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t m = i & 63u;
        std::uint8_t v;
        if (m == 0) v = 123;
        else if (m == 1) v = 34;
        else if (m == 2) v = 105;
        else if (m == 3) v = 100;
        else if (m == 4) v = 34;
        else if (m == 5) v = 58;
        else if (m == 10) v = 44;
        else if (m == 11) v = 34;
        else if (m == 12) v = 107;
        else if (m == 13) v = 34;
        else if (m == 14) v = 58;
        else if (m == 15) v = 34;
        else if (m == 19) v = 92;
        else if (m == 20) v = 34;
        else if (m == 23) v = 34;
        else if (m == 24) v = 44;
        else if (m == 25) v = 34;
        else if (m == 29) v = 34;
        else if (m == 30) v = 58;
        else if (m == 31) v = 34;
        else if (m == 33) v = 44;
        else if (m == 35) v = 44;
        else if (m == 37) v = 34;
        else if (m == 38) v = 44;
        else if (m == 45) v = 91;
        else if (m == 47) v = 44;
        else if (m == 49) v = 44;
        else if (m == 51) v = 93;
        else if (m == 52) v = 44;
        else if (m == 56) v = 58;
        else if (m == 62) v = 125;
        else if (m == 63) v = 10;
        else v = static_cast<std::uint8_t>(97u + (m % 26u));
        buf[i] = v;
    }
    std::cout << scan_json_csv_structural(buf.data(), n) << '\n';
    return 0;
}
