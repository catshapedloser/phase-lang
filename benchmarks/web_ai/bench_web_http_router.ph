pub fn parse_http_json_batch(slice: &[u8], batch_id: i64) -> i64 {
  let mut batch_acc: i64 = 0
  let mut st: i64 = 0
  let mut method_id: i64 = 0
  let mut route_id: i64 = 0
  let mut path_seg: i64 = 0
  let mut path_id: i64 = 0
  let mut hdr_kind: i64 = 0
  let mut content_len: i64 = 0
  let mut auth_tok: i64 = 0
  let mut json_key: i64 = 0
  let mut user_id: i64 = 0
  let mut latency_us: i64 = 0
  let mut status_code: i64 = 0
  let mut payload_bytes: i64 = 0
  let mut req_seq: i64 = 0

  for pos in 0..slice.len {
    let ch = slice[pos] as i64
    if st == 0 {
      if ch != 32 {
        if ch == 71 {
          method_id = 1
          st = 1
        } else if ch == 80 {
          st = 2
        } else if ch == 68 {
          method_id = 4
          st = 1
        }
      }
    } else if st == 2 {
      if ch == 79 {
        method_id = 2
      } else {
        method_id = 3
      }
      st = 1
    } else if st == 1 {
      if ch == 32 {
        path_seg = 0
        st = 3
      }
    } else if st == 3 {
      if ch == 32 {
        st = 5
      } else if ch == 47 {
        path_seg += 1
        st = 4
      } else if path_seg == 4 && ch >= 48 && ch <= 57 {
        path_id = path_id * 10 + (ch - 48)
      }
    } else if st == 4 {
      if ch == 32 {
        st = 5
      } else {
        if path_seg == 1 {
          if ch == 104 {
            route_id = 3
          } else if ch == 109 {
            route_id = 4
          } else if ch == 118 {
            route_id = 5
          }
        } else if path_seg == 3 {
          if ch == 117 {
            route_id = 1
          } else if ch == 111 {
            route_id = 2
          }
        } else if path_seg == 4 && ch >= 48 && ch <= 57 {
          path_id = ch - 48
        }
        st = 3
      }
    } else if st == 5 {
      if ch == 10 {
        st = 6
      }
    } else if st == 6 {
      if ch == 10 {
        st = 9
      } else if ch != 13 {
        if ch == 67 {
          hdr_kind = 1
        } else if ch == 88 {
          hdr_kind = 2
        } else {
          hdr_kind = 0
        }
        st = 7
      }
    } else if st == 7 {
      if ch == 58 {
        st = 8
      } else if ch == 10 {
        st = 6
      }
    } else if st == 8 {
      if ch >= 48 && ch <= 57 {
        if hdr_kind == 1 {
          content_len = content_len * 10 + (ch - 48)
        } else if hdr_kind == 2 {
          auth_tok = auth_tok * 10 + (ch - 48)
        }
      } else if ch == 10 {
        st = 6
      }
    } else if st == 9 {
      if ch == 123 {
        st = 10
      }
    } else if st == 10 {
      if ch == 34 {
        st = 11
      } else if ch == 125 {
        let route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF
        let body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF
        batch_acc += (route_sig ^ body_sig) & 0x7FFFFFFF
        req_seq += 1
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
        st = 0
      }
    } else if st == 11 {
      if ch == 117 {
        json_key = 1
      } else if ch == 108 {
        json_key = 2
      } else if ch == 115 {
        json_key = 3
      } else if ch == 112 {
        json_key = 4
      } else {
        json_key = 0
      }
      st = 12
    } else if st == 12 {
      if ch == 58 {
        st = 13
      }
    } else if st == 13 {
      if ch >= 48 && ch <= 57 {
        let d = ch - 48
        if json_key == 1 {
          user_id = user_id * 10 + d
        } else if json_key == 2 {
          latency_us = latency_us * 10 + d
        } else if json_key == 3 {
          status_code = status_code * 10 + d
        } else if json_key == 4 {
          payload_bytes = payload_bytes * 10 + d
        }
      } else if ch == 44 {
        st = 10
      } else if ch == 125 {
        let route_sig = (method_id * 131 + route_id * 977 + path_id * 37 + content_len * 13 + auth_tok * 7) & 0x7FFFFFFF
        let body_sig = (user_id * 53 + latency_us * 193 + status_code * 29 + payload_bytes * 11 + batch_id * 17 + req_seq * 23) & 0x7FFFFFFF
        batch_acc += (route_sig ^ body_sig) & 0x7FFFFFFF
        req_seq += 1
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
        st = 0
      }
    }
  }
  batch_acc
}

pub fn route_http_batches(buf: &[u8], out: &mut [i64], n_batches: usize, stride: usize, batch_bytes: usize)
  requires buf.len == (n_batches + 64usize) * stride && out.len == n_batches && batch_bytes == 64usize * stride
{
  par for b in 0..n_batches {
    let start = b * stride
    let end = start + batch_bytes
    out[b] = parse_http_json_batch(&buf[start..end], b as i64)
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

fn fill_corpus(buf: &mut [u8], n_frames: usize, stride: usize) {
  for idx in 0..buf.len {
    buf[idx] = 32u8
  }
  for f in 0..n_frames {
    let i = f as i64
    let mut p = f * stride
    let method_id = i & 3
    if method_id == 0 {
      buf[p] = 71u8; buf[p + 1usize] = 69u8; buf[p + 2usize] = 84u8; buf[p + 3usize] = 32u8
      p += 4usize
    } else if method_id == 1 {
      buf[p] = 80u8; buf[p + 1usize] = 79u8; buf[p + 2usize] = 83u8; buf[p + 3usize] = 84u8; buf[p + 4usize] = 32u8
      p += 5usize
    } else if method_id == 2 {
      buf[p] = 80u8; buf[p + 1usize] = 85u8; buf[p + 2usize] = 84u8; buf[p + 3usize] = 32u8
      p += 4usize
    } else {
      buf[p] = 68u8; buf[p + 1usize] = 69u8; buf[p + 2usize] = 76u8; buf[p + 3usize] = 69u8; buf[p + 4usize] = 84u8; buf[p + 5usize] = 69u8; buf[p + 6usize] = 32u8
      p += 7usize
    }

    let route_sel = ((i >> 2) + (i >> 5)) & 7
    let path_id = 1000 + ((i * 7919) & 65535)
    if route_sel == 0 || route_sel == 1 {
      // /api/v1/users/{id}
      buf[p] = 47u8; buf[p + 1usize] = 97u8; buf[p + 2usize] = 112u8; buf[p + 3usize] = 105u8
      buf[p + 4usize] = 47u8; buf[p + 5usize] = 118u8; buf[p + 6usize] = 49u8; buf[p + 7usize] = 47u8
      buf[p + 8usize] = 117u8; buf[p + 9usize] = 115u8; buf[p + 10usize] = 101u8; buf[p + 11usize] = 114u8; buf[p + 12usize] = 115u8; buf[p + 13usize] = 47u8
      p = put_dec(buf, p + 14usize, path_id)
    } else if route_sel == 2 || route_sel == 3 {
      // /api/v1/orders/{id}/items
      buf[p] = 47u8; buf[p + 1usize] = 97u8; buf[p + 2usize] = 112u8; buf[p + 3usize] = 105u8
      buf[p + 4usize] = 47u8; buf[p + 5usize] = 118u8; buf[p + 6usize] = 49u8; buf[p + 7usize] = 47u8
      buf[p + 8usize] = 111u8; buf[p + 9usize] = 114u8; buf[p + 10usize] = 100u8; buf[p + 11usize] = 101u8; buf[p + 12usize] = 114u8; buf[p + 13usize] = 115u8; buf[p + 14usize] = 47u8
      p = put_dec(buf, p + 15usize, path_id)
      buf[p] = 47u8; buf[p + 1usize] = 105u8; buf[p + 2usize] = 116u8; buf[p + 3usize] = 101u8; buf[p + 4usize] = 109u8; buf[p + 5usize] = 115u8
      p += 6usize
    } else if route_sel == 4 {
      // /health
      buf[p] = 47u8; buf[p + 1usize] = 104u8; buf[p + 2usize] = 101u8; buf[p + 3usize] = 97u8; buf[p + 4usize] = 108u8; buf[p + 5usize] = 116u8; buf[p + 6usize] = 104u8
      p += 7usize
    } else if route_sel == 5 {
      // /metrics
      buf[p] = 47u8; buf[p + 1usize] = 109u8; buf[p + 2usize] = 101u8; buf[p + 3usize] = 116u8; buf[p + 4usize] = 114u8; buf[p + 5usize] = 105u8; buf[p + 6usize] = 99u8; buf[p + 7usize] = 115u8
      p += 8usize
    } else {
      // /v2/infer
      buf[p] = 47u8; buf[p + 1usize] = 118u8; buf[p + 2usize] = 50u8; buf[p + 3usize] = 47u8; buf[p + 4usize] = 105u8; buf[p + 5usize] = 110u8; buf[p + 6usize] = 102u8; buf[p + 7usize] = 101u8; buf[p + 8usize] = 114u8
      p += 9usize
    }

    // " HTTP/1.1\r\nContent-Length: "
    buf[p] = 32u8; buf[p + 1usize] = 72u8; buf[p + 2usize] = 84u8; buf[p + 3usize] = 84u8; buf[p + 4usize] = 80u8
    buf[p + 5usize] = 47u8; buf[p + 6usize] = 49u8; buf[p + 7usize] = 46u8; buf[p + 8usize] = 49u8; buf[p + 9usize] = 13u8; buf[p + 10usize] = 10u8
    buf[p + 11usize] = 67u8; buf[p + 12usize] = 111u8; buf[p + 13usize] = 110u8; buf[p + 14usize] = 116u8; buf[p + 15usize] = 101u8; buf[p + 16usize] = 110u8; buf[p + 17usize] = 116u8; buf[p + 18usize] = 45u8
    buf[p + 19usize] = 76u8; buf[p + 20usize] = 101u8; buf[p + 21usize] = 110u8; buf[p + 22usize] = 103u8; buf[p + 23usize] = 116u8; buf[p + 24usize] = 104u8; buf[p + 25usize] = 58u8; buf[p + 26usize] = 32u8
    p += 27usize

    let uid = 10000 + ((i * 4999) & 65535)
    let lat = 50 + ((i * 3571) & 4095)
    let st_code = 200 + ((i >> 3) & 3) * 100 + ((i >> 5) & 7)
    let pbytes = 64 + ((i * 1237) & 8191)
    let auth_tok = 100000 + ((i * 9973) & 524287)
    let body_len = (53usize + dec_len(uid) + dec_len(lat) + dec_len(st_code) + dec_len(pbytes)) as i64

    p = put_dec(buf, p, body_len)
    // "\r\nX-Auth: "
    buf[p] = 13u8; buf[p + 1usize] = 10u8; buf[p + 2usize] = 88u8; buf[p + 3usize] = 45u8
    buf[p + 4usize] = 65u8; buf[p + 5usize] = 117u8; buf[p + 6usize] = 116u8; buf[p + 7usize] = 104u8; buf[p + 8usize] = 58u8; buf[p + 9usize] = 32u8
    p = put_dec(buf, p + 10usize, auth_tok)
    // "\r\n\r\n{\"user_id\":"
    buf[p] = 13u8; buf[p + 1usize] = 10u8; buf[p + 2usize] = 13u8; buf[p + 3usize] = 10u8
    buf[p + 4usize] = 123u8; buf[p + 5usize] = 34u8; buf[p + 6usize] = 117u8; buf[p + 7usize] = 115u8; buf[p + 8usize] = 101u8; buf[p + 9usize] = 114u8; buf[p + 10usize] = 95u8; buf[p + 11usize] = 105u8; buf[p + 12usize] = 100u8; buf[p + 13usize] = 34u8; buf[p + 14usize] = 58u8
    p = put_dec(buf, p + 15usize, uid)
    // ",\"latency_us\":"
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 108u8; buf[p + 3usize] = 97u8; buf[p + 4usize] = 116u8; buf[p + 5usize] = 101u8; buf[p + 6usize] = 110u8; buf[p + 7usize] = 99u8; buf[p + 8usize] = 121u8; buf[p + 9usize] = 95u8; buf[p + 10usize] = 117u8; buf[p + 11usize] = 115u8; buf[p + 12usize] = 34u8; buf[p + 13usize] = 58u8
    p = put_dec(buf, p + 14usize, lat)
    // ",\"status\":"
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 115u8; buf[p + 3usize] = 116u8; buf[p + 4usize] = 97u8; buf[p + 5usize] = 116u8; buf[p + 6usize] = 117u8; buf[p + 7usize] = 115u8; buf[p + 8usize] = 34u8; buf[p + 9usize] = 58u8
    p = put_dec(buf, p + 10usize, st_code)
    // ",\"payload_bytes\":"
    buf[p] = 44u8; buf[p + 1usize] = 34u8; buf[p + 2usize] = 112u8; buf[p + 3usize] = 97u8; buf[p + 4usize] = 121u8; buf[p + 5usize] = 108u8; buf[p + 6usize] = 111u8; buf[p + 7usize] = 97u8; buf[p + 8usize] = 100u8; buf[p + 9usize] = 95u8; buf[p + 10usize] = 98u8; buf[p + 11usize] = 121u8; buf[p + 12usize] = 116u8; buf[p + 13usize] = 101u8; buf[p + 14usize] = 115u8; buf[p + 15usize] = 34u8; buf[p + 16usize] = 58u8
    p = put_dec(buf, p + 17usize, pbytes)
    buf[p] = 125u8
  }
}

pub fn main() {
  region r {
    let n_batches: usize = 4096
    let stride: usize = 192
    let n_frames: usize = n_batches + 64usize
    let batch_bytes: usize = 64usize * stride
    let buf = alloc<u8>(n_frames * stride) in r
    let out = alloc<i64>(n_batches) in r
    fill_corpus(buf, n_frames, stride)
    route_http_batches(buf, out, n_batches, stride, batch_bytes)
    let mut total: i64 = 0
    for i in 0..out.len {
      total += out[i]
    }
    print_i64(total)
  }
}
