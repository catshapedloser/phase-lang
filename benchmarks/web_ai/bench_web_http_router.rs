fn parse_http_json_batch(slice: &[u8], batch_id: i64) -> i64 {
    let mut batch_acc: i64 = 0;
    let mut st: i64 = 0;
    let mut method_id: i64 = 0;
    let mut route_id: i64 = 0;
    let mut path_seg: i64 = 0;
    let mut path_id: i64 = 0;
    let mut hdr_kind: i64 = 0;
    let mut content_len: i64 = 0;
    let mut auth_tok: i64 = 0;
    let mut json_key: i64 = 0;
    let mut user_id: i64 = 0;
    let mut latency_us: i64 = 0;
    let mut status_code: i64 = 0;
    let mut payload_bytes: i64 = 0;
    let mut req_seq: i64 = 0;

    for &raw in slice {
        let ch = raw as i64;
        if st == 0 {
            if ch != 32 {
                if ch == 71 {
                    method_id = 1;
                    st = 1;
                } else if ch == 80 {
                    st = 2;
                } else if ch == 68 {
                    method_id = 4;
                    st = 1;
                }
            }
        } else if st == 2 {
            method_id = if ch == 79 { 2 } else { 3 };
            st = 1;
        } else if st == 1 {
            if ch == 32 {
                path_seg = 0;
                st = 3;
            }
        } else if st == 3 {
            if ch == 32 {
                st = 5;
            } else if ch == 47 {
                path_seg += 1;
                st = 4;
            } else if path_seg == 4 && (48..=57).contains(&ch) {
                path_id = path_id * 10 + (ch - 48);
            }
        } else if st == 4 {
            if ch == 32 {
                st = 5;
            } else {
                if path_seg == 1 {
                    if ch == 104 {
                        route_id = 3;
                    } else if ch == 109 {
                        route_id = 4;
                    } else if ch == 118 {
                        route_id = 5;
                    }
                } else if path_seg == 3 {
                    if ch == 117 {
                        route_id = 1;
                    } else if ch == 111 {
                        route_id = 2;
                    }
                } else if path_seg == 4 && (48..=57).contains(&ch) {
                    path_id = ch - 48;
                }
                st = 3;
            }
        } else if st == 5 {
            if ch == 10 {
                st = 6;
            }
        } else if st == 6 {
            if ch == 10 {
                st = 9;
            } else if ch != 13 {
                hdr_kind = if ch == 67 {
                    1
                } else if ch == 88 {
                    2
                } else {
                    0
                };
                st = 7;
            }
        } else if st == 7 {
            if ch == 58 {
                st = 8;
            } else if ch == 10 {
                st = 6;
            }
        } else if st == 8 {
            if (48..=57).contains(&ch) {
                if hdr_kind == 1 {
                    content_len = content_len * 10 + (ch - 48);
                } else if hdr_kind == 2 {
                    auth_tok = auth_tok * 10 + (ch - 48);
                }
            } else if ch == 10 {
                st = 6;
            }
        } else if st == 9 {
            if ch == 123 {
                st = 10;
            }
        } else if st == 10 {
            if ch == 34 {
                st = 11;
            } else if ch == 125 {
                let route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF;
                let body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF;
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
        } else if st == 11 {
            json_key = match ch {
                117 => 1,
                108 => 2,
                115 => 3,
                112 => 4,
                _ => 0,
            };
            st = 12;
        } else if st == 12 {
            if ch == 58 {
                st = 13;
            }
        } else if st == 13 {
            if (48..=57).contains(&ch) {
                let d = ch - 48;
                if json_key == 1 {
                    user_id = user_id * 10 + d;
                } else if json_key == 2 {
                    latency_us = latency_us * 10 + d;
                } else if json_key == 3 {
                    status_code = status_code * 10 + d;
                } else if json_key == 4 {
                    payload_bytes = payload_bytes * 10 + d;
                }
            } else if ch == 44 {
                st = 10;
            } else if ch == 125 {
                let route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF;
                let body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF;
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
    batch_acc
}

fn dec_len(v: i64) -> usize {
    if v >= 100000 { 6 }
    else if v >= 10000 { 5 }
    else if v >= 1000 { 4 }
    else if v >= 100 { 3 }
    else if v >= 10 { 2 }
    else { 1 }
}

fn put_dec(buf: &mut [u8], pos: usize, val: i64) -> usize {
    let n = dec_len(val);
    let mut v = val;
    let mut k = n;
    while k > 0 {
        k -= 1;
        buf[pos + k] = (48 + (v % 10)) as u8;
        v /= 10;
    }
    pos + n
}

fn put_bytes(buf: &mut [u8], pos: usize, s: &[u8]) -> usize {
    buf[pos..pos + s.len()].copy_from_slice(s);
    pos + s.len()
}

fn fill_corpus(buf: &mut [u8], n_frames: usize, stride: usize) {
    buf.fill(32);
    for f in 0..n_frames {
        let i = f as i64;
        let mut p = f * stride;
        let method_id = i & 3;
        p = match method_id {
            0 => put_bytes(buf, p, b"GET "),
            1 => put_bytes(buf, p, b"POST "),
            2 => put_bytes(buf, p, b"PUT "),
            _ => put_bytes(buf, p, b"DELETE "),
        };

        let route_sel = ((i >> 2) + (i >> 5)) & 7;
        let path_id = 1000 + ((i * 7919) & 65535);
        if route_sel == 0 || route_sel == 1 {
            p = put_bytes(buf, p, b"/api/v1/users/");
            p = put_dec(buf, p, path_id);
        } else if route_sel == 2 || route_sel == 3 {
            p = put_bytes(buf, p, b"/api/v1/orders/");
            p = put_dec(buf, p, path_id);
            p = put_bytes(buf, p, b"/items");
        } else if route_sel == 4 {
            p = put_bytes(buf, p, b"/health");
        } else if route_sel == 5 {
            p = put_bytes(buf, p, b"/metrics");
        } else {
            p = put_bytes(buf, p, b"/v2/infer");
        }

        p = put_bytes(buf, p, b" HTTP/1.1\r\nContent-Length: ");
        let uid = 10000 + ((i * 4999) & 65535);
        let lat = 50 + ((i * 3571) & 4095);
        let st_code = 200 + ((i >> 3) & 3) * 100 + ((i >> 5) & 7);
        let pbytes = 64 + ((i * 1237) & 8191);
        let auth_tok = 100000 + ((i * 9973) & 524287);
        let body_len = (53 + dec_len(uid) + dec_len(lat) + dec_len(st_code) + dec_len(pbytes)) as i64;

        p = put_dec(buf, p, body_len);
        p = put_bytes(buf, p, b"\r\nX-Auth: ");
        p = put_dec(buf, p, auth_tok);
        p = put_bytes(buf, p, b"\r\n\r\n{\"user_id\":");
        p = put_dec(buf, p, uid);
        p = put_bytes(buf, p, b",\"latency_us\":");
        p = put_dec(buf, p, lat);
        p = put_bytes(buf, p, b",\"status\":");
        p = put_dec(buf, p, st_code);
        p = put_bytes(buf, p, b",\"payload_bytes\":");
        p = put_dec(buf, p, pbytes);
        buf[p] = b'}';
    }
}

fn main() {
    let n_batches: usize = 4096;
    let stride: usize = 192;
    let n_frames: usize = n_batches + 64;
    let batch_bytes: usize = 64 * stride;
    let mut buf = vec![0u8; n_frames * stride];
    let mut out = vec![0i64; n_batches];

    fill_corpus(&mut buf, n_frames, stride);
    for b in 0..n_batches {
        let start = b * stride;
        out[b] = parse_http_json_batch(&buf[start..start + batch_bytes], b as i64);
    }
    let total: i64 = out.iter().sum();
    println!("{}", total);
}
