pub fn fill_xorshift32(arr: &mut [u32], seed: u32)
  requires arr.len == 2000000
{
  let mut state: u32 = seed
  for i in 0..arr.len {
    state = state ^ (state << 13u32)
    state = state ^ (state >> 17u32)
    state = state ^ (state << 5u32)
    arr[i] = state
  }
}

pub fn radix_pass(src: &[u32], dst: &mut [u32], counts: &mut [u32], shift: u32)
  requires src.len == 2000000 && dst.len == 2000000 && counts.len == 256 && shift < 32u32
{
  for b in 0..counts.len {
    counts[b] = 0u32
  }
  for i in 0..src.len {
    let bucket: usize = ((src[i] >> shift) & 255u32) as usize
    counts[bucket] = counts[bucket] + 1u32
  }
  let mut total: u32 = 0u32
  for b in 0..counts.len {
    let c: u32 = counts[b]
    counts[b] = total
    total = total + c
  }
  for i in 0..src.len {
    let v: u32 = src[i]
    let bucket: usize = ((v >> shift) & 255u32) as usize
    let pos: usize = counts[bucket] as usize
    counts[bucket] = (pos + 1usize) as u32
    dst[pos] = v
  }
}

pub fn verify_sorted(arr: &[u32]) -> i64
  requires arr.len == 2000000
{
  let mut ok: i64 = 1
  let mut prev: u32 = 0u32
  for i in 0..arr.len {
    let cur: u32 = arr[i]
    if i > 0usize && cur < prev {
      ok = 0
    }
    prev = cur
  }
  ok
}

pub fn weighted_checksum(arr: &[u32]) -> i64
  requires arr.len == 2000000
{
  let mut acc: u64 = 0u64
  for i in 0..arr.len {
    let w: u64 = (i + 1usize) as u64
    acc = acc + w * (arr[i] as u64)
  }
  acc as i64
}

pub fn main() {
  region r {
    let n: usize = 2000000
    let src = alloc<u32>(n) in r
    let dst = alloc<u32>(n) in r
    let counts = alloc<u32>(256usize) in r

    fill_xorshift32(src, 2654435769u32)

    radix_pass(src, dst, counts, 0u32)
    radix_pass(dst, src, counts, 8u32)
    radix_pass(src, dst, counts, 16u32)
    radix_pass(dst, src, counts, 24u32)

    let sorted: i64 = verify_sorted(src)
    let checksum: i64 = weighted_checksum(src)

    if sorted == 1 {
      print_str("sorted=1")
    } else {
      print_str("sorted=0")
    }
    print_i64(checksum)
  }
}
