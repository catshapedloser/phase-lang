// Real Web JSON/CSV structural byte-scanner benchmark (32 MiB payload)
// Tracks string quotes, backslash escapes, structural delimiters, lines, and FNV-1a structural hash.

pub fn scan_json_csv_structural(buf: &[u8]) -> i64
  requires buf.len > 0
{
  let mut in_str: i64 = 0
  let mut escaped: i64 = 0
  let mut structural_count: i64 = 0
  let mut line_count: i64 = 0
  let mut quote_count: i64 = 0
  let mut hash: u64 = 14695981039346656037
  let n = buf.len
  for i in 0..n {
    let b = buf[i]
    if in_str != 0 {
      if escaped != 0 {
        escaped = 0
      } else if b == 92 {
        escaped = 1
      } else if b == 34 {
        in_str = 0
        quote_count += 1
        hash = (hash ^ ((i as u64) & 0xFF)) * 1099511628211
      }
    } else {
      if b == 34 {
        in_str = 1
        quote_count += 1
      } else if b == 123 || b == 125 || b == 91 || b == 93 || b == 58 || b == 44 {
        structural_count += 1
        hash = (hash ^ (b as u64)) * 1099511628211
      } else if b == 10 {
        line_count += 1
        structural_count += 1
        hash = (hash ^ 10) * 1099511628211
      }
    }
  }
  ((hash & 0x3FFFFFFF) as i64) + structural_count + quote_count + line_count
}

pub fn main() {
  region r {
    // 32 MiB realistic JSON/CSV record stream (64-byte repeating pattern with quotes, escapes, delimiters)
    let n: usize = 33554432
    let buf = alloc<u8>(n) in r
    // Pattern: {"id":1234,"k":"val\"ok","csv":"a,b,c","arr":[1,2,3],"f":true}\n (64 bytes)
    let mut i: usize = 0
    while i < n {
      let m = i & 63
      buf[i] = if m == 0 { 123 }       // {
      else if m == 1 { 34 }            // "
      else if m == 2 { 105 }           // i
      else if m == 3 { 100 }           // d
      else if m == 4 { 34 }            // "
      else if m == 5 { 58 }            // :
      else if m == 10 { 44 }           // ,
      else if m == 11 { 34 }           // "
      else if m == 12 { 107 }          // k
      else if m == 13 { 34 }           // "
      else if m == 14 { 58 }           // :
      else if m == 15 { 34 }           // "
      else if m == 19 { 92 }           // backslash
      else if m == 20 { 34 }           // escaped "
      else if m == 23 { 34 }           // "
      else if m == 24 { 44 }           // ,
      else if m == 25 { 34 }           // "
      else if m == 29 { 34 }           // "
      else if m == 30 { 58 }           // :
      else if m == 31 { 34 }           // "
      else if m == 33 { 44 }           // comma inside string (must NOT count!)
      else if m == 35 { 44 }           // comma inside string (must NOT count!)
      else if m == 37 { 34 }           // "
      else if m == 38 { 44 }           // ,
      else if m == 45 { 91 }           // [
      else if m == 47 { 44 }           // ,
      else if m == 49 { 44 }           // ,
      else if m == 51 { 93 }           // ]
      else if m == 52 { 44 }           // ,
      else if m == 56 { 58 }           // :
      else if m == 62 { 125 }          // }
      else if m == 63 { 10 }           // \n
      else { (97 + (m % 26)) as u8 }
      i += 1
    }
    let out = scan_json_csv_structural(buf)
    print_i64(out)
  }
}
