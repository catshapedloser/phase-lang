#simd
#tile(64)
pub fn fill_xorshift32(arr: &mut [u32], seed: u32)
  requires arr.len == 2000000
{
  let mut x: u32 = seed
  for i in 0usize..2000000usize {
    x = x ^ (x << 13u32)
    x = x ^ (x >> 17u32)
    x = x ^ (x << 5u32)
    arr[i] = x
  }
}

#simd
#tile(64)
pub fn radix_pass(src: &[u32], dst: &mut [u32], counts: &mut [u32], shift: u32)
  requires src.len == 2000000 && dst.len == 2000000 && counts.len == 256 && shift < 32u32
{
  for b in 0usize..256usize {
    counts[b] = 0u32
  }
  for i in 0usize..2000000usize {
    let bucket: usize = ((src[i] >> shift) & 255u32) as usize
    counts[bucket] = counts[bucket] + 1u32
  }
  let mut total: u32 = 0u32
  for b in 0usize..256usize {
    let c: u32 = counts[b]
    counts[b] = total
    total = total + c
  }
  for i in 0usize..2000000usize {
    let v: u32 = src[i]
    let bucket: usize = ((v >> shift) & 255u32) as usize
    let pos: usize = counts[bucket] as usize
    if pos < 2000000usize {
      counts[bucket] = (pos + 1usize) as u32
      dst[pos] = v
    }
  }
}

pub fn verify_sorted(arr: &[u32]) -> i64
  requires arr.len == 2000000
{
  let mut ok: i64 = 1
  let mut prev: u32 = arr[0usize]
  for i in 1usize..2000000usize {
    let cur: u32 = arr[i]
    if cur < prev {
      ok = 0
    }
    prev = cur
  }
  ok
}

pub fn compute_checksum(arr: &[u32]) -> i64
  requires arr.len == 2000000
{
  let mut chk: i64 = 0
  let mut i: usize = 0usize
  while i < 2000000usize {
    chk = (chk * 31 + (arr[i] as i64)) & 2147483647
    i = i + 1000usize
  }
  chk = (chk * 31 + (arr[0usize] as i64)) & 2147483647
  chk = (chk * 31 + (arr[1999999usize] as i64)) & 2147483647
  chk
}

pub fn main() {
  region r {
    let n: usize = 2000000
    let src = alloc<u32>(n) in r
    let dst = alloc<u32>(n) in r
    let counts = alloc<u32>(256usize) in r

    fill_xorshift32(src, 305419896u32)

    radix_pass(src, dst, counts, 0u32)
    radix_pass(dst, src, counts, 8u32)
    radix_pass(src, dst, counts, 16u32)
    radix_pass(dst, src, counts, 24u32)

    let sorted: i64 = verify_sorted(src)
    let chk: i64 = compute_checksum(src)

    if sorted == 1 {
      print_str("sorted=1")
    } else {
      print_str("sorted=0")
    }
    print_i64(chk)
  }
}
