#simd
#tile(64)
pub fn fdtd_step(
  u_prev: &[f64],
  u_curr: &[f64],
  u_next: &mut [f64],
  c2: &[f64]
)
  requires u_prev.len == 65536 && u_curr.len == 65536 && u_next.len == 65536 && c2.len == 65536
{
  par for idx in 0usize..65536usize {
    let y = idx >> 8usize
    let x = idx & 255usize
    if idx >= 256usize && idx < 65280usize && x >= 1usize && x < 255usize {
      let center = u_curr[idx]
      let lap = u_curr[idx - 1usize] + u_curr[idx + 1usize] + u_curr[idx - 256usize] + u_curr[idx + 256usize] - 4.0 * center
      let damp: f64 = if y < 8usize || y >= 248usize || x < 8usize || x >= 248usize { 0.996 } else { 1.0 }
      u_next[idx] = damp * (2.0 * center - u_prev[idx] + c2[idx] * lap)
    } else {
      u_next[idx] = 0.0
    }
  }
}

pub fn init_medium(c2: &mut [f64])
  requires c2.len == 65536
{
  for y in 0usize..256usize {
    let row = y * 256usize
    let dy = (y as i64) - 128
    let dy2 = dy * dy
    let base: f64 = if y < 88usize {
      0.15
    } else if y < 176usize {
      0.19
    } else {
      0.13
    }
    for x in 0usize..256usize {
      let dx = (x as i64) - 128
      let r2 = dx * dx + dy2
      if r2 <= 676 {
        c2[row + x] = 0.22
      } else {
        c2[row + x] = base
      }
    }
  }
}

pub fn checksum_field(u: &[f64]) -> i64
  requires u.len == 65536
{
  let mut sum: i64 = 0
  for idx in 0usize..65536usize {
    let q = (u[idx] * 1000000.0) as i64
    let w = ((idx % 131usize) + 1usize) as i64
    sum = sum + q * w
  }
  sum
}

pub fn main() {
  region r {
    let n: usize = 65536
    let steps: usize = 80
    let src1: usize = 100usize * 256usize + 100usize
    let src2: usize = 100usize * 256usize + 156usize

    let u0 = alloc<f64>(n) in r
    let u1 = alloc<f64>(n) in r
    let u2 = alloc<f64>(n) in r
    let c2 = alloc<f64>(n) in r

    for i in 0usize..n {
      u0[i] = 0.0
      u1[i] = 0.0
      u2[i] = 0.0
    }

    init_medium(c2)

    for t in 0usize..steps {
      let d: f64 = ((t as f64) - 12.0) * 0.22
      let a: f64 = d * d
      let amp: f64 = (1.0 - 2.0 * a) / (1.0 + a * a * 2.5)
      let phase = t % 3usize
      if phase == 0usize {
        u1[src1] = u1[src1] + amp
        u1[src2] = u1[src2] + amp
        fdtd_step(u0, u1, u2, c2)
      } else if phase == 1usize {
        u2[src1] = u2[src1] + amp
        u2[src2] = u2[src2] + amp
        fdtd_step(u1, u2, u0, c2)
      } else {
        u0[src1] = u0[src1] + amp
        u0[src2] = u0[src2] + amp
        fdtd_step(u2, u0, u1, c2)
      }
    }

    let last = (steps - 1usize) % 3usize
    let ck: i64 = if last == 0usize {
      checksum_field(u2)
    } else if last == 1usize {
      checksum_field(u0)
    } else {
      checksum_field(u1)
    }
    print_i64(ck)
  }
}
