pub fn compute_accelerations(
  px: &[f64],
  py: &[f64],
  pz: &[f64],
  mass: &[f64],
  ax: &mut [f64],
  ay: &mut [f64],
  az: &mut [f64]
)
  requires px.len == 2048 && py.len == 2048 && pz.len == 2048 && mass.len == 2048 && ax.len == 2048 && ay.len == 2048 && az.len == 2048
{
  par for i in 0usize..2048usize {
    let xi = px[i]
    let yi = py[i]
    let zi = pz[i]
    let mut fx: f64 = 0.0
    let mut fy: f64 = 0.0
    let mut fz: f64 = 0.0
    for j in 0usize..2048usize {
      let dx = px[j] - xi
      let dy = py[j] - yi
      let dz = pz[j] - zi
      let r2 = dx * dx + dy * dy + dz * dz + 0.01
      let inv_r = 1.0 / sqrt(r2)
      let inv_r3 = inv_r * inv_r * inv_r
      let f = mass[j] * inv_r3
      fx = fx + dx * f
      fy = fy + dy * f
      fz = fz + dz * f
    }
    ax[i] = fx
    ay[i] = fy
    az[i] = fz
  }
}

pub fn integrate_bodies(
  px: &mut [f64],
  py: &mut [f64],
  pz: &mut [f64],
  vx: &mut [f64],
  vy: &mut [f64],
  vz: &mut [f64],
  ax: &[f64],
  ay: &[f64],
  az: &[f64]
)
  requires px.len == 2048 && py.len == 2048 && pz.len == 2048 && vx.len == 2048 && vy.len == 2048 && vz.len == 2048 && ax.len == 2048 && ay.len == 2048 && az.len == 2048
{
  par for i in 0usize..2048usize {
    let vxi = vx[i] + ax[i] * 0.005
    let vyi = vy[i] + ay[i] * 0.005
    let vzi = vz[i] + az[i] * 0.005
    vx[i] = vxi
    vy[i] = vyi
    vz[i] = vzi
    px[i] = px[i] + vxi * 0.005
    py[i] = py[i] + vyi * 0.005
    pz[i] = pz[i] + vzi * 0.005
  }
}

pub fn init_bodies(
  px: &mut [f64],
  py: &mut [f64],
  pz: &mut [f64],
  vx: &mut [f64],
  vy: &mut [f64],
  vz: &mut [f64],
  mass: &mut [f64]
)
  requires px.len == 2048 && py.len == 2048 && pz.len == 2048 && vx.len == 2048 && vy.len == 2048 && vz.len == 2048 && mass.len == 2048
{
  let mut s: i64 = 123456789
  let inv: f64 = 1.0 / 2147483648.0
  for i in 0usize..2048usize {
    s = (s * 1664525 + 1013904223) & 2147483647
    px[i] = (s as f64) * inv * 10.0 - 5.0
    s = (s * 1664525 + 1013904223) & 2147483647
    py[i] = (s as f64) * inv * 10.0 - 5.0
    s = (s * 1664525 + 1013904223) & 2147483647
    pz[i] = (s as f64) * inv * 10.0 - 5.0
    s = (s * 1664525 + 1013904223) & 2147483647
    vx[i] = (s as f64) * inv * 0.2 - 0.1
    s = (s * 1664525 + 1013904223) & 2147483647
    vy[i] = (s as f64) * inv * 0.2 - 0.1
    s = (s * 1664525 + 1013904223) & 2147483647
    vz[i] = (s as f64) * inv * 0.2 - 0.1
    s = (s * 1664525 + 1013904223) & 2147483647
    mass[i] = 0.5 + (s as f64) * inv * 1.5
  }
}

pub fn checksum_bodies(px: &[f64], py: &[f64], pz: &[f64]) -> i64
  requires px.len == 2048 && py.len == 2048 && pz.len == 2048
{
  let mut sum: i64 = 0
  for i in 0usize..2048usize {
    let qx = floor(px[i] * 1000.0) as i64
    let qy = floor(py[i] * 1000.0) as i64
    let qz = floor(pz[i] * 1000.0) as i64
    sum = sum + qx + qy + qz
  }
  sum
}

pub fn main() {
  region r {
    let n: usize = 2048
    let steps: usize = 40

    let px = alloc<f64>(n) in r
    let py = alloc<f64>(n) in r
    let pz = alloc<f64>(n) in r
    let vx = alloc<f64>(n) in r
    let vy = alloc<f64>(n) in r
    let vz = alloc<f64>(n) in r
    let ax = alloc<f64>(n) in r
    let ay = alloc<f64>(n) in r
    let az = alloc<f64>(n) in r
    let mass = alloc<f64>(n) in r

    init_bodies(px, py, pz, vx, vy, vz, mass)

    for step in 0usize..steps {
      compute_accelerations(px, py, pz, mass, ax, ay, az)
      integrate_bodies(px, py, pz, vx, vy, vz, ax, ay, az)
    }

    let ck = checksum_bodies(px, py, pz)
    print_i64(ck)
  }
}
