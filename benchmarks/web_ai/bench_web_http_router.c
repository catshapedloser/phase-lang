#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int64_t parse_http_json_batch(const uint8_t *slice, size_t len, int64_t batch_id) {
    int64_t batch_acc = 0;
    int64_t st = 0;
    int64_t method_id = 0;
    int64_t route_id = 0;
    int64_t path_seg = 0;
    int64_t path_id = 0;
    int64_t hdr_kind = 0;
    int64_t content_len = 0;
    int64_t auth_tok = 0;
    int64_t json_key = 0;
    int64_t user_id = 0;
    int64_t latency_us = 0;
    int64_t status_code = 0;
    int64_t payload_bytes = 0;
    int64_t req_seq = 0;

    for (size_t pos = 0; pos < len; pos++) {
        int64_t ch = (int64_t)slice[pos];
        if (st == 0) {
            if (ch != 32) {
                if (ch == 71) {
                    method_id = 1;
                    st = 1;
                } else if (ch == 80) {
                    st = 2;
                } else if (ch == 68) {
                    method_id = 4;
                    st = 1;
                }
            }
        } else if (st == 2) {
            if (ch == 79) {
                method_id = 2;
            } else {
                method_id = 3;
            }
            st = 1;
        } else if (st == 1) {
            if (ch == 32) {
                path_seg = 0;
                st = 3;
            }
        } else if (st == 3) {
            if (ch == 32) {
                st = 5;
            } else if (ch == 47) {
                path_seg += 1;
                st = 4;
            } else if (path_seg == 4 && ch >= 48 && ch <= 57) {
                path_id = path_id * 10 + (ch - 48);
            }
        } else if (st == 4) {
            if (ch == 32) {
                st = 5;
            } else {
                if (path_seg == 1) {
                    if (ch == 104) {
                        route_id = 3;
                    } else if (ch == 109) {
                        route_id = 4;
                    } else if (ch == 118) {
                        route_id = 5;
                    }
                } else if (path_seg == 3) {
                    if (ch == 117) {
                        route_id = 1;
                    } else if (ch == 111) {
                        route_id = 2;
                    }
                } else if (path_seg == 4 && ch >= 48 && ch <= 57) {
                    path_id = ch - 48;
                }
                st = 3;
            }
        } else if (st == 5) {
            if (ch == 10) {
                st = 6;
            }
        } else if (st == 6) {
            if (ch == 10) {
                st = 9;
            } else if (ch != 13) {
                if (ch == 67) {
                    hdr_kind = 1;
                } else if (ch == 88) {
                    hdr_kind = 2;
                } else {
                    hdr_kind = 0;
                }
                st = 7;
            }
        } else if (st == 7) {
            if (ch == 58) {
                st = 8;
            } else if (ch == 10) {
                st = 6;
            }
        } else if (st == 8) {
            if (ch >= 48 && ch <= 57) {
                if (hdr_kind == 1) {
                    content_len = content_len * 10 + (ch - 48);
                } else if (hdr_kind == 2) {
                    auth_tok = auth_tok * 10 + (ch - 48);
                }
            } else if (ch == 10) {
                st = 6;
            }
        } else if (st == 9) {
            if (ch == 123) {
                st = 10;
            }
        } else if (st == 10) {
            if (ch == 34) {
                st = 11;
            } else if (ch == 125) {
                int64_t route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF;
                int64_t body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF;
                batch_acc += (route_sig ^ body_sig) & 0x7FFFFFFF;
                req_seq += 1;
                method_id = 0;
                route_id = 0;
                path_seg = 0;
                path_id = 0;
                hdr_kind = 0;
                content_len = 0;
                auth_tok = 0;
                json_key = 0;
                user_id = 0;
                latency_us = 0;
                status_code = 0;
                payload_bytes = 0;
                st = 0;
            }
        } else if (st == 11) {
            if (ch == 117) {
                json_key = 1;
            } else if (ch == 108) {
                json_key = 2;
            } else if (ch == 115) {
                json_key = 3;
            } else if (ch == 112) {
                json_key = 4;
            } else {
                json_key = 0;
            }
            st = 12;
        } else if (st == 12) {
            if (ch == 58) {
                st = 13;
            }
        } else if (st == 13) {
            if (ch >= 48 && ch <= 57) {
                int64_t d = ch - 48;
                if (json_key == 1) {
                    user_id = user_id * 10 + d;
                } else if (json_key == 2) {
                    latency_us = latency_us * 10 + d;
                } else if (json_key == 3) {
                    status_code = status_code * 10 + d;
                } else if (json_key == 4) {
                    payload_bytes = payload_bytes * 10 + d;
                }
            } else if (ch == 44) {
                st = 10;
            } else if (ch == 125) {
                int64_t route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF;
                int64_t body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF;
                batch_acc += (route_sig ^ body_sig) & 0x7FFFFFFF;
                req_seq += 1;
                method_id = 0;
                route_id = 0;
                path_seg = 0;
                path_id = 0;
                hdr_kind = 0;
                content_len = 0;
                auth_tok = 0;
                json_key = 0;
                user_id = 0;
                latency_us = 0;
                status_code = 0;
                payload_bytes = 0;
                st = 0;
            }
        }
    }
    return batch_acc;
}

static size_t dec_len(int64_t v) {
    if (v >= 100000) return 6;
    if (v >= 10000) return 5;
    if (v >= 1000) return 4;
    if (v >= 100) return 3;
    if (v >= 10) return 2;
    return 1;
}

static size_t put_dec(uint8_t *buf, size_t pos, int64_t val) {
    size_t n = dec_len(val);
    int64_t v = val;
    size_t k = n;
    while (k > 0) {
        k -= 1;
        buf[pos + k] = (uint8_t)(48 + (v % 10));
        v /= 10;
    }
    return pos + n;
}

static size_t put_str(uint8_t *buf, size_t pos, const char *s) {
    size_t n = strlen(s);
    memcpy(buf + pos, s, n);
    return pos + n;
}

static void fill_corpus(uint8_t *buf, size_t n_frames, size_t stride) {
    memset(buf, 32, n_frames * stride);
    for (size_t f = 0; f < n_frames; f++) {
        int64_t i = (int64_t)f;
        size_t p = f * stride;
        int64_t method_id = i & 3;
        if (method_id == 0) p = put_str(buf, p, "GET ");
        else if (method_id == 1) p = put_str(buf, p, "POST ");
        else if (method_id == 2) p = put_str(buf, p, "PUT ");
        else p = put_str(buf, p, "DELETE ");

        int64_t route_sel = ((i >> 2) + (i >> 5)) & 7;
        int64_t path_id = 1000 + ((i * 7919) & 65535);
        if (route_sel == 0 || route_sel == 1) {
            p = put_str(buf, p, "/api/v1/users/");
            p = put_dec(buf, p, path_id);
        } else if (route_sel == 2 || route_sel == 3) {
            p = put_str(buf, p, "/api/v1/orders/");
            p = put_dec(buf, p, path_id);
            p = put_str(buf, p, "/items");
        } else if (route_sel == 4) {
            p = put_str(buf, p, "/health");
        } else if (route_sel == 5) {
            p = put_str(buf, p, "/metrics");
        } else {
            p = put_str(buf, p, "/v2/infer");
        }

        p = put_str(buf, p, " HTTP/1.1\r\nContent-Length: ");
        int64_t uid = 10000 + ((i * 4999) & 65535);
        int64_t lat = 50 + ((i * 3571) & 4095);
        int64_t st_code = 200 + ((i >> 3) & 3) * 100 + ((i >> 5) & 7);
        int64_t pbytes = 64 + ((i * 1237) & 8191);
        int64_t auth_tok = 100000 + ((i * 9973) & 524287);
        int64_t body_len = (int64_t)(53 + dec_len(uid) + dec_len(lat) + dec_len(st_code) + dec_len(pbytes));

        p = put_dec(buf, p, body_len);
        p = put_str(buf, p, "\r\nX-Auth: ");
        p = put_dec(buf, p, auth_tok);
        p = put_str(buf, p, "\r\n\r\n{\"user_id\":");
        p = put_dec(buf, p, uid);
        p = put_str(buf, p, ",\"latency_us\":");
        p = put_dec(buf, p, lat);
        p = put_str(buf, p, ",\"status\":");
        p = put_dec(buf, p, st_code);
        p = put_str(buf, p, ",\"payload_bytes\":");
        p = put_dec(buf, p, pbytes);
        buf[p] = '}';
    }
}

int main(void) {
    const size_t n_batches = 4096;
    const size_t stride = 192;
    const size_t n_frames = n_batches + 64;
    const size_t batch_bytes = 64 * stride;
    uint8_t *buf = (uint8_t *)malloc(n_frames * stride);
    int64_t *out = (int64_t *)malloc(n_batches * sizeof(int64_t));
    if (!buf || !out) return 1;

    fill_corpus(buf, n_frames, stride);
    for (size_t b = 0; b < n_batches; b++) {
        out[b] = parse_http_json_batch(buf + b * stride, batch_bytes, (int64_t)b);
    }
    int64_t total = 0;
    for (size_t i = 0; i < n_batches; i++) {
        total += out[i];
    }
    printf("%lld\n", (long long)total);
    free(out);
    free(buf);
    return 0;
}
