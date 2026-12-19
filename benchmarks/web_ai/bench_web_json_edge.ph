// 8-Language Web Edge JSON Payload Parser + Policy Filter + Authenticated Digest Gateway
// Wave 30 (:45 Web/WASM/AI/ML) - Phase Language benchmark

pub fn parse_and_auth_req(slice: &[u8], pass_id: i64) -> i64 {
  let m1: i64 = 668265261   // 0x27D4EB2D
  let m2: i64 = 374761393   // 0x165667B1
  let m3: i64 = 73244475    // 0x045D9F3B
  let mask32: i64 = 4294967295 // 0xFFFFFFFF

  let mut h0: i64 = (1315423911 ^ (pass_id * 131)) & mask32
  let mut h1: i64 = (2654435761 ^ (pass_id * 977)) & mask32

  let mut in_str: i64 = 0
  let mut esc: i64 = 0
  let mut depth: i64 = 0
  let mut struct_cnt: i64 = 0
  let mut brace_ok: i64 = 1

  let mut key_id: i64 = 0
  let mut val_state: i64 = 0

  let mut id: i64 = 0
  let mut uid: i64 = 0
  let mut tier: i64 = 0
  let mut lat_us: i64 = 0
  let mut bytes_val: i64 = 0
  let mut ok_flag: i64 = 0

  for pos in 0..slice.len {
    let ch = slice[pos] as i64

    // Streaming SipHash-style Mix over raw payload bytes (exact 32-bit modular lanes)
    h0 = ((h0 ^ ch) * m1) & mask32
    let mix_term = ((ch << 5) ^ (h0 >> 7)) & mask32
    h1 = (((h1 + mix_term) & mask32) * m2) & mask32

    if in_str == 1 {
      if esc == 1 {
        esc = 0
      } else if ch == 92 {
        esc = 1
      } else if ch == 34 {
        in_str = 0
      } else if val_state == 1 {
        if ch == 105 {
          key_id = 1
        } else if ch == 117 {
          key_id = 2
        } else if ch == 116 {
          key_id = 3
        } else if ch == 108 {
          key_id = 4
        } else if ch == 98 {
          key_id = 5
        } else if ch == 111 {
          key_id = 6
        } else {
          key_id = 0
        }
        val_state = 2
      }
    } else {
      if ch == 34 {
        in_str = 1
        if val_state == 0 {
          val_state = 1
        }
      } else if ch == 123 {
        depth += 1
        struct_cnt += 1
      } else if ch == 125 {
        depth -= 1
        struct_cnt += 1
        if depth < 0 {
          brace_ok = 0
        }
        val_state = 0
      } else if ch == 58 {
        struct_cnt += 1
        val_state = 3
      } else if ch == 44 {
        struct_cnt += 1
        val_state = 0
      } else if val_state == 3 {
        if ch >= 48 && ch <= 57 {
          let d = ch - 48
          if key_id == 1 {
            id = (id * 10 + d) & 1073741823
          } else if key_id == 2 {
            uid = (uid * 10 + d) & 1073741823
          } else if key_id == 3 {
            tier = (tier * 10 + d) & 1023
          } else if key_id == 4 {
            lat_us = (lat_us * 10 + d) & 1048575
          } else if key_id == 5 {
            bytes_val = (bytes_val * 10 + d) & 1048575
          }
        } else if key_id == 6 && ch == 116 {
          ok_flag = 1
        }
      }
    }
  }

  if depth != 0 {
    brace_ok = 0
  }

  // Edge gateway policy filter: rate-limit bucket, tier SLA check, anomaly score
  let bucket = (uid ^ (tier * 131)) & 1023
  let mut sla_limit: i64 = 4000
  if tier == 0 {
    sla_limit = 250
  } else if tier == 1 {
    sla_limit = 800
  } else if tier == 2 {
    sla_limit = 2000
  }
  let mut sla_ok: i64 = 0
  if lat_us <= sla_limit {
    sla_ok = 1
  }
  let mut brace_pen: i64 = 0
  if brace_ok == 0 {
    brace_pen = 1000
  }
  let anomaly = (bytes_val >> 6) + (lat_us >> 4) + (struct_cnt * 7) + brace_pen
  let policy = ((bucket << 4) ^ (sla_ok << 2) ^ (ok_flag << 1) ^ brace_ok ^ anomaly) & mask32

  // Keyed authenticated digest finalization
  h0 = ((h0 ^ (id & mask32) ^ (uid & mask32) ^ policy) * m1) & mask32
  h1 = ((h1 ^ (lat_us & mask32) ^ (bytes_val & mask32) ^ (struct_cnt & mask32)) * m2) & mask32
  h0 = (h0 ^ (h1 >> 13)) & mask32
  h1 = (((h1 + h0) & mask32) * m3) & mask32
  h0 = (h0 ^ (h0 >> 15) ^ h1) & mask32
  h0
}

pub fn run_json_edge_pass(buf: &[u8], out_mac: &mut [i64], n_reqs: usize, stride: usize, pass_id: i64)
  requires buf.len == n_reqs * stride && out_mac.len == n_reqs
{
  par for i in 0..n_reqs {
    let start = i * stride
    let end = start + stride
    out_mac[i] = parse_and_auth_req(&buf[start..end], pass_id)
  }
}

fn dec_len(v: i64) -> usize {
  if v >= 100000 {
    6usize
  } else if v >= 10000 {
    5usize
  } else if v >= 1000 {
    4usize
  } else if v >= 100 {
    3usize
  } else if v >= 10 {
    2usize
  } else {
    1usize
  }
}

fn put_dec(buf: &mut [u8], pos: usize, val: i64) -> usize {
  let n = dec_len(val)
  let mut v = val
  let mut k = n
  while k > 0usize {
    k -= 1usize
    let d = v % 10
    buf[pos + k] = (48 + d) as u8
    v = v / 10
  }
  pos + n
}

fn fill_corpus(buf: &mut [u8], n_reqs: usize, stride: usize) {
  for idx in 0..buf.len {
    buf[idx] = 32u8
  }
  for r in 0..n_reqs {
    let i = r as i64
    let mut p = r * stride
    let req_id = 1000 + i
    let uid = 10000 + ((i * 4999) & 131071)
    let tier = (i >> 2) & 3
    let lat_us = 20 + ((i * 3571) & 4095)
    let pbytes = 64 + ((i * 1237) & 8191)
    let ok_val = (i & 15) != 15
    let path_sel = (i >> 1) & 3
    let has_esc = (i & 3) == 0

    // {"id":
    buf[p] = 123u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 105u8; buf[p + 3usize] = 100u8; buf[p + 4usize] = 34u8; buf[p + 5usize] = 58u8
    p = put_dec(buf, p + 6usize, req_id)

    // ,"uid":
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 117u8; buf[p + 3usize] = 105u8; buf[p + 4usize] = 100u8; buf[p + 5usize] = 34u8; buf[p + 6usize] = 58u8
    p = put_dec(buf, p + 7usize, uid)

    // ,"tier":
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 116u8; buf[p + 3usize] = 105u8; buf[p + 4usize] = 101u8; buf[p + 5usize] = 114u8; buf[p + 6usize] = 34u8; buf[p + 7usize] = 58u8
    p = put_dec(buf, p + 8usize, tier)

    // ,"lat_us":
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 108u8; buf[p + 3usize] = 97u8; buf[p + 4usize] = 116u8; buf[p + 5usize] = 95u8; buf[p + 6usize] = 117u8; buf[p + 7usize] = 115u8; buf[p + 8usize] = 34u8; buf[p + 9usize] = 58u8
    p = put_dec(buf, p + 10usize, lat_us)

    // ,"bytes":
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 98u8; buf[p + 3usize] = 121u8; buf[p + 4usize] = 116u8; buf[p + 5usize] = 101u8; buf[p + 6usize] = 115u8; buf[p + 7usize] = 34u8; buf[p + 8usize] = 58u8
    p = put_dec(buf, p + 9usize, pbytes)

    // ,"ok":true  or  ,"ok":false
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 111u8; buf[p + 3usize] = 107u8; buf[p + 4usize] = 34u8; buf[p + 5usize] = 58u8
    p += 6usize
    if ok_val {
      buf[p] = 116u8; buf[p + 1usize] = 114u8; buf[p + 2usize] = 117u8; buf[p + 3usize] = 101u8
      p += 4usize
    } else {
      buf[p] = 102u8; buf[p + 1usize] = 97u8; buf[p + 2usize] = 108u8; buf[p + 3usize] = 115u8; buf[p + 4usize] = 101u8
      p += 5usize
    }

    // ,"path":"/v1/
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 112u8; buf[p + 3usize] = 97u8; buf[p + 4usize] = 116u8; buf[p + 5usize] = 104u8; buf[p + 6usize] = 34u8; buf[p + 7usize] = 58u8; buf[p + 8usize] = 34u8
    buf[p + 9usize] = 47u8; buf[p + 10usize] = 118u8; buf[p + 11usize] = 49u8; buf[p + 12usize] = 47u8
    p += 13usize
    if path_sel == 0 {
      // infer/
      buf[p] = 105u8; buf[p + 1usize] = 110u8; buf[p + 2usize] = 102u8; buf[p + 3usize] = 101u8; buf[p + 4usize] = 114u8; buf[p + 5usize] = 47u8
      p += 6usize
    } else if path_sel == 1 {
      // score/
      buf[p] = 115u8; buf[p + 1usize] = 99u8; buf[p + 2usize] = 111u8; buf[p + 3usize] = 114u8; buf[p + 4usize] = 101u8; buf[p + 5usize] = 47u8
      p += 6usize
    } else if path_sel == 2 {
      // embed/
      buf[p] = 101u8; buf[p + 1usize] = 109u8; buf[p + 2usize] = 98u8; buf[p + 3usize] = 101u8; buf[p + 4usize] = 100u8; buf[p + 5usize] = 47u8
      p += 6usize
    } else {
      // chat/
      buf[p] = 99u8; buf[p + 1usize] = 104u8; buf[p + 2usize] = 97u8; buf[p + 3usize] = 116u8; buf[p + 4usize] = 47u8
      p += 5usize
    }
    p = put_dec(buf, p, req_id)
    if has_esc {
      // \"ok"}
      buf[p] = 92u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 111u8; buf[p + 3usize] = 107u8; buf[p + 4usize] = 34u8; buf[p + 5usize] = 125u8
    } else {
      // "}
      buf[p] = 34u8; buf[p + 1usize] = 125u8
    }
  }
}

pub fn main() {
  region r {
    let n_reqs: usize = 16384
    let stride: usize = 256
    let passes: i64 = 20
    let buf = alloc<u8>(n_reqs * stride) in r
    let out_mac = alloc<i64>(n_reqs) in r
    fill_corpus(buf, n_reqs, stride)
    let mut total: i64 = 0
    for p in 0..passes {
      run_json_edge_pass(buf, out_mac, n_reqs, stride, p)
      for i in 0..out_mac.len {
        total += out_mac[i]
      }
    }
    print_i64(total)
  }
}
