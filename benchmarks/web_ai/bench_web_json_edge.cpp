// 8-Language Web Edge JSON Payload Parser + Policy Filter + Authenticated Digest Gateway
// Wave 30 (:45 Web/WASM/AI/ML) - C++20 (clang++-19 -O3)

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline int64_t parse_and_auth_req(const uint8_t* slice, size_t len, int64_t pass_id) {
    constexpr int64_t m1 = 668265261LL;
    constexpr int64_t m2 = 374761393LL;
    constexpr int64_t m3 = 73244475LL;
    constexpr int64_t mask32 = 0xFFFFFFFFLL;

    int64_t h0 = (1315423911LL ^ (pass_id * 131LL)) & mask32;
    int64_t h1 = (2654435761LL ^ (pass_id * 977LL)) & mask32;

    int64_t in_str = 0;
    int64_t esc = 0;
    int64_t depth = 0;
    int64_t struct_cnt = 0;
    int64_t brace_ok = 1;

    int64_t key_id = 0;
    int64_t val_state = 0;

    int64_t id = 0;
    int64_t uid = 0;
    int64_t tier = 0;
    int64_t lat_us = 0;
    int64_t bytes_val = 0;
    int64_t ok_flag = 0;

    for (size_t pos = 0; pos < len; pos++) {
        const int64_t ch = static_cast<int64_t>(slice[pos]);

        h0 = ((h0 ^ ch) * m1) & mask32;
        const int64_t mix_term = ((ch << 5) ^ (h0 >> 7)) & mask32;
        h1 = (((h1 + mix_term) & mask32) * m2) & mask32;

        if (in_str == 1) {
            if (esc == 1) {
                esc = 0;
            } else if (ch == 92) {
                esc = 1;
            } else if (ch == 34) {
                in_str = 0;
            } else if (val_state == 1) {
                if (ch == 105) key_id = 1;
                else if (ch == 117) key_id = 2;
                else if (ch == 116) key_id = 3;
                else if (ch == 108) key_id = 4;
                else if (ch == 98) key_id = 5;
                else if (ch == 111) key_id = 6;
                else key_id = 0;
                val_state = 2;
            }
        } else {
            if (ch == 34) {
                in_str = 1;
                if (val_state == 0) val_state = 1;
            } else if (ch == 123) {
                depth += 1;
                struct_cnt += 1;
            } else if (ch == 125) {
                depth -= 1;
                struct_cnt += 1;
                if (depth < 0) brace_ok = 0;
                val_state = 0;
            } else if (ch == 58) {
                struct_cnt += 1;
                val_state = 3;
            } else if (ch == 44) {
                struct_cnt += 1;
                val_state = 0;
            } else if (val_state == 3) {
                if (ch >= 48 && ch <= 57) {
                    const int64_t d = ch - 48;
                    if (key_id == 1) id = (id * 10 + d) & 1073741823LL;
                    else if (key_id == 2) uid = (uid * 10 + d) & 1073741823LL;
                    else if (key_id == 3) tier = (tier * 10 + d) & 1023LL;
                    else if (key_id == 4) lat_us = (lat_us * 10 + d) & 1048575LL;
                    else if (key_id == 5) bytes_val = (bytes_val * 10 + d) & 1048575LL;
                } else if (key_id == 6 && ch == 116) {
                    ok_flag = 1;
                }
            }
        }
    }

    if (depth != 0) brace_ok = 0;

    const int64_t bucket = (uid ^ (tier * 131LL)) & 1023LL;
    int64_t sla_limit = 4000LL;
    if (tier == 0) sla_limit = 250LL;
    else if (tier == 1) sla_limit = 800LL;
    else if (tier == 2) sla_limit = 2000LL;
    const int64_t sla_ok = (lat_us <= sla_limit) ? 1LL : 0LL;
    const int64_t brace_pen = (brace_ok == 0) ? 1000LL : 0LL;
    const int64_t anomaly = (bytes_val >> 6) + (lat_us >> 4) + (struct_cnt * 7LL) + brace_pen;
    const int64_t policy = ((bucket << 4) ^ (sla_ok << 2) ^ (ok_flag << 1) ^ brace_ok ^ anomaly) & mask32;

    h0 = ((h0 ^ (id & mask32) ^ (uid & mask32) ^ policy) * m1) & mask32;
    h1 = ((h1 ^ (lat_us & mask32) ^ (bytes_val & mask32) ^ (struct_cnt & mask32)) * m2) & mask32;
    h0 = (h0 ^ (h1 >> 13)) & mask32;
    h1 = (((h1 + h0) & mask32) * m3) & mask32;
    h0 = (h0 ^ (h0 >> 15) ^ h1) & mask32;
    return h0;
}

static size_t dec_len(int64_t v) {
    if (v >= 100000) return 6;
    if (v >= 10000) return 5;
    if (v >= 1000) return 4;
    if (v >= 100) return 3;
    if (v >= 10) return 2;
    return 1;
}

static size_t put_dec(uint8_t* buf, size_t pos, int64_t val) {
    size_t n = dec_len(val);
    int64_t v = val;
    for (size_t k = n; k > 0; k--) {
        buf[pos + k - 1] = static_cast<uint8_t>(48 + (v % 10));
        v /= 10;
    }
    return pos + n;
}

static void fill_corpus(uint8_t* buf, size_t n_reqs, size_t stride) {
    std::memset(buf, 32, n_reqs * stride);
    for (size_t r = 0; r < n_reqs; r++) {
        int64_t i = static_cast<int64_t>(r);
        size_t p = r * stride;
        int64_t req_id = 1000 + i;
        int64_t uid = 10000 + ((i * 4999) & 131071);
        int64_t tier = (i >> 2) & 3;
        int64_t lat_us = 20 + ((i * 3571) & 4095);
        int64_t pbytes = 64 + ((i * 1237) & 8191);
        bool ok_val = (i & 15) != 15;
        int64_t path_sel = (i >> 1) & 3;
        bool has_esc = (i & 3) == 0;

        std::memcpy(buf + p, "{\"id\":", 6); p += 6;
        p = put_dec(buf, p, req_id);
        std::memcpy(buf + p, ",\"uid\":", 7); p += 7;
        p = put_dec(buf, p, uid);
        std::memcpy(buf + p, ",\"tier\":", 8); p += 8;
        p = put_dec(buf, p, tier);
        std::memcpy(buf + p, ",\"lat_us\":", 10); p += 10;
        p = put_dec(buf, p, lat_us);
        std::memcpy(buf + p, ",\"bytes\":", 9); p += 9;
        p = put_dec(buf, p, pbytes);
        std::memcpy(buf + p, ",\"ok\":", 6); p += 6;
        if (ok_val) {
            std::memcpy(buf + p, "true", 4); p += 4;
        } else {
            std::memcpy(buf + p, "false", 5); p += 5;
        }
        std::memcpy(buf + p, ",\"path\":\"/v1/", 13); p += 13;
        if (path_sel == 0) {
            std::memcpy(buf + p, "infer/", 6); p += 6;
        } else if (path_sel == 1) {
            std::memcpy(buf + p, "score/", 6); p += 6;
        } else if (path_sel == 2) {
            std::memcpy(buf + p, "embed/", 6); p += 6;
        } else {
            std::memcpy(buf + p, "chat/", 5); p += 5;
        }
        p = put_dec(buf, p, req_id);
        if (has_esc) {
            std::memcpy(buf + p, "\\\"ok\"}", 6);
        } else {
            std::memcpy(buf + p, "\"}", 2);
        }
    }
}

int main() {
    constexpr size_t n_reqs = 16384;
    constexpr size_t stride = 256;
    constexpr int64_t passes = 20;
    std::vector<uint8_t> buf(n_reqs * stride, 32);
    std::vector<int64_t> out_mac(n_reqs, 0);

    fill_corpus(buf.data(), n_reqs, stride);

    auto t0 = std::chrono::steady_clock::now();
    int64_t total = 0;
    for (int64_t p = 0; p < passes; p++) {
        for (size_t i = 0; i < n_reqs; i++) {
            out_mac[i] = parse_and_auth_req(buf.data() + i * stride, stride, p);
        }
        for (size_t i = 0; i < n_reqs; i++) {
            total += out_mac[i];
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double rps = static_cast<double>(n_reqs * passes) / (ms / 1000.0);
    std::printf("checksum=%lld ms=%.3f reqs_per_sec=%.0f\n", static_cast<long long>(total), ms, rps);
    return 0;
}
