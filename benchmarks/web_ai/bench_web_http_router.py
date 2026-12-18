def parse_http_json_batch(slice_bytes: memoryview, batch_id: int) -> int:
    batch_acc = 0
    st = 0
    method_id = 0
    route_id = 0
    path_seg = 0
    path_id = 0
    hdr_kind = 0
    content_len = 0
    auth_tok = 0
    json_key = 0
    user_id = 0
    latency_us = 0
    status_code = 0
    payload_bytes = 0
    req_seq = 0

    for ch in slice_bytes:
        if st == 0:
            if ch != 32:
                if ch == 71:
                    method_id = 1
                    st = 1
                elif ch == 80:
                    st = 2
                elif ch == 68:
                    method_id = 4
                    st = 1
        elif st == 2:
            method_id = 2 if ch == 79 else 3
            st = 1
        elif st == 1:
            if ch == 32:
                path_seg = 0
                st = 3
        elif st == 3:
            if ch == 32:
                st = 5
            elif ch == 47:
                path_seg += 1
                st = 4
            elif path_seg == 4 and 48 <= ch <= 57:
                path_id = path_id * 10 + (ch - 48)
        elif st == 4:
            if ch == 32:
                st = 5
            else:
                if path_seg == 1:
                    if ch == 104:
                        route_id = 3
                    elif ch == 109:
                        route_id = 4
                    elif ch == 118:
                        route_id = 5
                elif path_seg == 3:
                    if ch == 117:
                        route_id = 1
                    elif ch == 111:
                        route_id = 2
                elif path_seg == 4 and 48 <= ch <= 57:
                    path_id = ch - 48
                st = 3
        elif st == 5:
            if ch == 10:
                st = 6
        elif st == 6:
            if ch == 10:
                st = 9
            elif ch != 13:
                if ch == 67:
                    hdr_kind = 1
                elif ch == 88:
                    hdr_kind = 2
                else:
                    hdr_kind = 0
                st = 7
        elif st == 7:
            if ch == 58:
                st = 8
            elif ch == 10:
                st = 6
        elif st == 8:
            if 48 <= ch <= 57:
                if hdr_kind == 1:
                    content_len = content_len * 10 + (ch - 48)
                elif hdr_kind == 2:
                    auth_tok = auth_tok * 10 + (ch - 48)
            elif ch == 10:
                st = 6
        elif st == 9:
            if ch == 123:
                st = 10
        elif st == 10:
            if ch == 34:
                st = 11
            elif ch == 125:
                route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF
                body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF
                batch_acc += (route_sig ^ body_sig) & 0x7FFFFFFF
                req_seq += 1
                method_id = route_id = path_seg = path_id = hdr_kind = content_len = auth_tok = 0
                json_key = user_id = latency_us = status_code = payload_bytes = 0
                st = 0
        elif st == 11:
            if ch == 117:
                json_key = 1
            elif ch == 108:
                json_key = 2
            elif ch == 115:
                json_key = 3
            elif ch == 112:
                json_key = 4
            else:
                json_key = 0
            st = 12
        elif st == 12:
            if ch == 58:
                st = 13
        elif st == 13:
            if 48 <= ch <= 57:
                d = ch - 48
                if json_key == 1:
                    user_id = user_id * 10 + d
                elif json_key == 2:
                    latency_us = latency_us * 10 + d
                elif json_key == 3:
                    status_code = status_code * 10 + d
                elif json_key == 4:
                    payload_bytes = payload_bytes * 10 + d
            elif ch == 44:
                st = 10
            elif ch == 125:
                route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF
                body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF
                batch_acc += (route_sig ^ body_sig) & 0x7FFFFFFF
                req_seq += 1
                method_id = route_id = path_seg = path_id = hdr_kind = content_len = auth_tok = 0
                json_key = user_id = latency_us = status_code = payload_bytes = 0
                st = 0
    return batch_acc


def fill_corpus(n_frames: int, stride: int) -> bytearray:
    buf = bytearray(b" " * (n_frames * stride))
    methods = ("GET ", "POST ", "PUT ", "DELETE ")
    for f in range(n_frames):
        method = methods[f & 3]
        route_sel = ((f >> 2) + (f >> 5)) & 7
        path_id = 1000 + ((f * 7919) & 65535)
        if route_sel in (0, 1):
            path = f"/api/v1/users/{path_id}"
        elif route_sel in (2, 3):
            path = f"/api/v1/orders/{path_id}/items"
        elif route_sel == 4:
            path = "/health"
        elif route_sel == 5:
            path = "/metrics"
        else:
            path = "/v2/infer"

        uid = 10000 + ((f * 4999) & 65535)
        lat = 50 + ((f * 3571) & 4095)
        st_code = 200 + ((f >> 3) & 3) * 100 + ((f >> 5) & 7)
        pbytes = 64 + ((f * 1237) & 8191)
        auth_tok = 100000 + ((f * 9973) & 524287)
        body = f'{{"user_id":{uid},"latency_us":{lat},"status":{st_code},"payload_bytes":{pbytes}}}'
        frame = f"{method}{path} HTTP/1.1\r\nContent-Length: {len(body)}\r\nX-Auth: {auth_tok}\r\n\r\n{body}".encode("ascii")
        start = f * stride
        buf[start : start + len(frame)] = frame
    return buf


def main() -> None:
    n_batches = 4096
    stride = 192
    n_frames = n_batches + 64
    batch_bytes = 64 * stride
    buf = fill_corpus(n_frames, stride)
    mv = memoryview(buf)
    total = 0
    for b in range(n_batches):
        start = b * stride
        total += parse_http_json_batch(mv[start : start + batch_bytes], b)
    print(total)


if __name__ == "__main__":
    main()
