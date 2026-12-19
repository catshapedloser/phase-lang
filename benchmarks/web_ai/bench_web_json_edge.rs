// 8-Language Web Edge JSON Payload Parser + Policy Filter + Authenticated Digest Gateway
// Wave 30 (:45 Web/WASM/AI/ML) - Rust (rustc -O)

use std::time::Instant;

#[inline(always)]
fn parse_and_auth_req(slice: &[u8], pass_id: i64) -> i64 {
    const M1: i64 = 668265261;
    const M2: i64 = 374761393;
    const M3: i64 = 73244475;
    const MASK32: i64 = 0xFFFF_FFFF;

    let mut h0: i64 = (1315423911 ^ (pass_id * 131)) & MASK32;
    let mut h1: i64 = (2654435761 ^ (pass_id * 977)) & MASK32;

    let mut in_str: i64 = 0;
    let mut esc: i64 = 0;
    let mut depth: i64 = 0;
    let mut struct_cnt: i64 = 0;
    let mut brace_ok: i64 = 1;

    let mut key_id: i64 = 0;
    let mut val_state: i64 = 0;

    let mut id: i64 = 0;
    let mut uid: i64 = 0;
    let mut tier: i64 = 0;
    let mut lat_us: i64 = 0;
    let mut bytes_val: i64 = 0;
    let mut ok_flag: i64 = 0;

    for &b in slice {
        let ch = b as i64;

        h0 = ((h0 ^ ch) * M1) & MASK32;
        let mix_term = ((ch << 5) ^ (h0 >> 7)) & MASK32;
        h1 = (((h1 + mix_term) & MASK32) * M2) & MASK32;

        if in_str == 1 {
            if esc == 1 {
                esc = 0;
            } else if ch == 92 {
                esc = 1;
            } else if ch == 34 {
                in_str = 0;
            } else if val_state == 1 {
                key_id = match ch {
                    105 => 1,
                    117 => 2,
                    116 => 3,
                    108 => 4,
                    98 => 5,
                    111 => 6,
                    _ => 0,
                };
                val_state = 2;
            }
        } else if ch == 34 {
            in_str = 1;
            if val_state == 0 {
                val_state = 1;
            }
        } else if ch == 123 {
            depth += 1;
            struct_cnt += 1;
        } else if ch == 125 {
            depth -= 1;
            struct_cnt += 1;
            if depth < 0 {
                brace_ok = 0;
            }
            val_state = 0;
        } else if ch == 58 {
            struct_cnt += 1;
            val_state = 3;
        } else if ch == 44 {
            struct_cnt += 1;
            val_state = 0;
        } else if val_state == 3 {
            if ch >= 48 && ch <= 57 {
                let d = ch - 48;
                match key_id {
                    1 => id = (id * 10 + d) & 1073741823,
                    2 => uid = (uid * 10 + d) & 1073741823,
                    3 => tier = (tier * 10 + d) & 1023,
                    4 => lat_us = (lat_us * 10 + d) & 1048575,
                    5 => bytes_val = (bytes_val * 10 + d) & 1048575,
                    _ => {}
                }
            } else if key_id == 6 && ch == 116 {
                ok_flag = 1;
            }
        }
    }

    if depth != 0 {
        brace_ok = 0;
    }

    let bucket = (uid ^ (tier * 131)) & 1023;
    let sla_limit = match tier {
        0 => 250,
        1 => 800,
        2 => 2000,
        _ => 4000,
    };
    let sla_ok = if lat_us <= sla_limit { 1 } else { 0 };
    let brace_pen = if brace_ok == 0 { 1000 } else { 0 };
    let anomaly = (bytes_val >> 6) + (lat_us >> 4) + (struct_cnt * 7) + brace_pen;
    let policy = ((bucket << 4) ^ (sla_ok << 2) ^ (ok_flag << 1) ^ brace_ok ^ anomaly) & MASK32;

    h0 = ((h0 ^ (id & MASK32) ^ (uid & MASK32) ^ policy) * M1) & MASK32;
    h1 = ((h1 ^ (lat_us & MASK32) ^ (bytes_val & MASK32) ^ (struct_cnt & MASK32)) * M2) & MASK32;
    h0 = (h0 ^ (h1 >> 13)) & MASK32;
    h1 = (((h1 + h0) & MASK32) * M3) & MASK32;
    h0 = (h0 ^ (h0 >> 15) ^ h1) & MASK32;
    h0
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
    for k in (0..n).rev() {
        buf[pos + k] = (48 + (v % 10)) as u8;
        v /= 10;
    }
    pos + n
}

fn fill_corpus(buf: &mut [u8], n_reqs: usize, stride: usize) {
    buf.fill(32);
    for r in 0..n_reqs {
        let i = r as i64;
        let mut p = r * stride;
        let req_id = 1000 + i;
        let uid = 10000 + ((i * 4999) & 131071);
        let tier = (i >> 2) & 3;
        let lat_us = 20 + ((i * 3571) & 4095);
        let pbytes = 64 + ((i * 1237) & 8191);
        let ok_val = (i & 15) != 15;
        let path_sel = (i >> 1) & 3;
        let has_esc = (i & 3) == 0;

        let s1 = b"{\"id\":";
        buf[p..p + s1.len()].copy_from_slice(s1); p += s1.len();
        p = put_dec(buf, p, req_id);
        let s2 = b",\"uid\":";
        buf[p..p + s2.len()].copy_from_slice(s2); p += s2.len();
        p = put_dec(buf, p, uid);
        let s3 = b",\"tier\":";
        buf[p..p + s3.len()].copy_from_slice(s3); p += s3.len();
        p = put_dec(buf, p, tier);
        let s4 = b",\"lat_us\":";
        buf[p..p + s4.len()].copy_from_slice(s4); p += s4.len();
        p = put_dec(buf, p, lat_us);
        let s5 = b",\"bytes\":";
        buf[p..p + s5.len()].copy_from_slice(s5); p += s5.len();
        p = put_dec(buf, p, pbytes);
        let s6 = if ok_val { b",\"ok\":true".as_slice() } else { b",\"ok\":false".as_slice() };
        buf[p..p + s6.len()].copy_from_slice(s6); p += s6.len();
        let s7 = match path_sel {
            0 => b",\"path\":\"/v1/infer/".as_slice(),
            1 => b",\"path\":\"/v1/score/".as_slice(),
            2 => b",\"path\":\"/v1/embed/".as_slice(),
            _ => b",\"path\":\"/v1/chat/".as_slice(),
        };
        buf[p..p + s7.len()].copy_from_slice(s7); p += s7.len();
        p = put_dec(buf, p, req_id);
        let s8 = if has_esc { b"\\\"ok\"}".as_slice() } else { b"\"}".as_slice() };
        buf[p..p + s8.len()].copy_from_slice(s8);
    }
}

fn main() {
    let n_reqs: usize = 16384;
    let stride: usize = 256;
    let passes: i64 = 20;
    let mut buf = vec![32u8; n_reqs * stride];
    let mut out_mac = vec![0i64; n_reqs];

    fill_corpus(&mut buf, n_reqs, stride);

    let t0 = Instant::now();
    let mut total: i64 = 0;
    for p in 0..passes {
        for i in 0..n_reqs {
            let start = i * stride;
            out_mac[i] = parse_and_auth_req(&buf[start..start + stride], p);
        }
        for i in 0..n_reqs {
            total += out_mac[i];
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rps = (n_reqs as f64 * passes as f64) / (ms / 1000.0);
    println!("checksum={} ms={:.3} reqs_per_sec={:.0}", total, ms, rps);
}
