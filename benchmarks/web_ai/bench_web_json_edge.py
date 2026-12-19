# 8-Language Web Edge JSON Payload Parser + Policy Filter + Authenticated Digest Gateway
# Wave 30 (:45 Web/WASM/AI/ML) - Python 3

import time

M1 = 668265261
M2 = 374761393
M3 = 73244475
MASK32 = 0xFFFFFFFF


def parse_and_auth_req(buf: bytes, start: int, length: int, pass_id: int) -> int:
    h0 = (1315423911 ^ (pass_id * 131)) & MASK32
    h1 = (2654435761 ^ (pass_id * 977)) & MASK32

    in_str = 0
    esc = 0
    depth = 0
    struct_cnt = 0
    brace_ok = 1

    key_id = 0
    val_state = 0

    req_id = 0
    uid = 0
    tier = 0
    lat_us = 0
    bytes_val = 0
    ok_flag = 0

    for ch in buf[start:start + length]:
        h0 = ((h0 ^ ch) * M1) & MASK32
        mix_term = ((ch << 5) ^ (h0 >> 7)) & MASK32
        h1 = (((h1 + mix_term) & MASK32) * M2) & MASK32

        if in_str == 1:
            if esc == 1:
                esc = 0
            elif ch == 92:
                esc = 1
            elif ch == 34:
                in_str = 0
            elif val_state == 1:
                if ch == 105:
                    key_id = 1
                elif ch == 117:
                    key_id = 2
                elif ch == 116:
                    key_id = 3
                elif ch == 108:
                    key_id = 4
                elif ch == 98:
                    key_id = 5
                elif ch == 111:
                    key_id = 6
                else:
                    key_id = 0
                val_state = 2
        else:
            if ch == 34:
                in_str = 1
                if val_state == 0:
                    val_state = 1
            elif ch == 123:
                depth += 1
                struct_cnt += 1
            elif ch == 125:
                depth -= 1
                struct_cnt += 1
                if depth < 0:
                    brace_ok = 0
                val_state = 0
            elif ch == 58:
                struct_cnt += 1
                val_state = 3
            elif ch == 44:
                struct_cnt += 1
                val_state = 0
            elif val_state == 3:
                if 48 <= ch <= 57:
                    d = ch - 48
                    if key_id == 1:
                        req_id = (req_id * 10 + d) & 1073741823
                    elif key_id == 2:
                        uid = (uid * 10 + d) & 1073741823
                    elif key_id == 3:
                        tier = (tier * 10 + d) & 1023
                    elif key_id == 4:
                        lat_us = (lat_us * 10 + d) & 1048575
                    elif key_id == 5:
                        bytes_val = (bytes_val * 10 + d) & 1048575
                elif key_id == 6 and ch == 116:
                    ok_flag = 1

    if depth != 0:
        brace_ok = 0

    bucket = (uid ^ (tier * 131)) & 1023
    if tier == 0:
        sla_limit = 250
    elif tier == 1:
        sla_limit = 800
    elif tier == 2:
        sla_limit = 2000
    else:
        sla_limit = 4000
    sla_ok = 1 if lat_us <= sla_limit else 0
    brace_pen = 1000 if brace_ok == 0 else 0
    anomaly = (bytes_val >> 6) + (lat_us >> 4) + (struct_cnt * 7) + brace_pen
    policy = ((bucket << 4) ^ (sla_ok << 2) ^ (ok_flag << 1) ^ brace_ok ^ anomaly) & MASK32

    h0 = ((h0 ^ (req_id & MASK32) ^ (uid & MASK32) ^ policy) * M1) & MASK32
    h1 = ((h1 ^ (lat_us & MASK32) ^ (bytes_val & MASK32) ^ (struct_cnt & MASK32)) * M2) & MASK32
    h0 = (h0 ^ (h1 >> 13)) & MASK32
    h1 = (((h1 + h0) & MASK32) * M3) & MASK32
    h0 = (h0 ^ (h0 >> 15) ^ h1) & MASK32
    return h0


def fill_corpus(n_reqs: int, stride: int) -> bytearray:
    buf = bytearray(b" " * (n_reqs * stride))
    paths = (b"infer/", b"score/", b"embed/", b"chat/")
    for r in range(n_reqs):
        req_id = 1000 + r
        uid = 10000 + ((r * 4999) & 131071)
        tier = (r >> 2) & 3
        lat_us = 20 + ((r * 3571) & 4095)
        pbytes = 64 + ((r * 1237) & 8191)
        ok_s = b"true" if (r & 15) != 15 else b"false"
        path_s = paths[(r >> 1) & 3]
        tail_s = b'\\"ok"}' if (r & 3) == 0 else b'"}'
        rec = (
            b'{"id":' + str(req_id).encode()
            + b',"uid":' + str(uid).encode()
            + b',"tier":' + str(tier).encode()
            + b',"lat_us":' + str(lat_us).encode()
            + b',"bytes":' + str(pbytes).encode()
            + b',"ok":' + ok_s
            + b',"path":"/v1/' + path_s + str(req_id).encode()
            + tail_s
        )
        p = r * stride
        buf[p:p + len(rec)] = rec
    return buf


def main() -> None:
    n_reqs = 16384
    stride = 256
    passes = 20
    buf = bytes(fill_corpus(n_reqs, stride))
    out_mac = [0] * n_reqs

    t0 = time.perf_counter()
    total = 0
    for p in range(passes):
        for i in range(n_reqs):
            out_mac[i] = parse_and_auth_req(buf, i * stride, stride, p)
        total += sum(out_mac)
    ms = (time.perf_counter() - t0) * 1000.0
    rps = (n_reqs * passes) / (ms / 1000.0)
    print(f"checksum={total} ms={ms:.3f} reqs_per_sec={rps:.0f}")


if __name__ == "__main__":
    main()
