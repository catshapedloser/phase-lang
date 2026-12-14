pub fn step_physics_and_score(px: &mut [f32], py: &mut [f32], pz: &mut [f32], vx: &mut [f32], vy: &mut [f32], vz: &mut [f32], mass: &[f32], w: &[f32], scores: &mut [f32], dt: f32, damping: f32, n: usize)
  requires px.len == n && py.len == n && pz.len == n && vx.len == n && vy.len == n && vz.len == n && mass.len == n && w.len == 16 && scores.len == n
{
  let sub_dt = dt * 0.25f32
  par for i in 0..n {
    let mut x = px[i]
    let mut y = py[i]
    let mut z = pz[i]
    let mut cvx = vx[i]
    let mut cvy = vy[i]
    let mut cvz = vz[i]
    let m_i = mass[i]
    let inv_m = 1.0f32 / m_i
    for sub in 0..4 {
      let r2 = x * x + y * y + z * z + 0.25f32
      let inv_r = 1.0f32 / (r2 * 0.5f32 + 1.0f32)
      let fx = -0.15f32 * x * inv_r - 0.04f32 * cvx
      let fy = -0.15f32 * y * inv_r - 9.81f32 * m_i * 0.01f32 - 0.04f32 * cvy
      let fz = -0.15f32 * z * inv_r - 0.04f32 * cvz
      cvx = (cvx + fx * inv_m * sub_dt) * damping
      cvy = (cvy + fy * inv_m * sub_dt) * damping
      cvz = (cvz + fz * inv_m * sub_dt) * damping
      x += cvx * sub_dt
      y += cvy * sub_dt
      z += cvz * sub_dt
      let _sub = sub
    }
    vx[i] = cvx
    vy[i] = cvy
    vz[i] = cvz
    px[i] = x
    py[i] = y
    pz[i] = z
    let h0 = w[0] * x + w[1] * y + w[2] * cvx + w[3] * cvy + w[12]
    let h1 = w[4] * y + w[5] * z + w[6] * cvy + w[7] * cvz + w[13]
    let h2 = w[8] * x + w[9] * z + w[10] * cvx + w[11] * cvz + w[14]
    let a0 = if h0 > 0.0f32 {
      h0
    } else {
      0.0f32
    }
    let a1 = if h1 > 0.0f32 {
      h1
    } else {
      0.0f32
    }
    let a2 = if h2 > 0.0f32 {
      h2
    } else {
      0.0f32
    }
    scores[i] = a0 * 0.5f32 + a1 * 0.35f32 + a2 * 0.15f32 + w[15]
  }
}

pub fn sum_npc_scores(scores: &[f32], n: usize) -> f64
  requires scores.len == n
{
  par reduce(+, 0.0) for i in 0..n {
    scores[i] as f64
  }
}

pub fn main() {
  let n: usize = 65536
  let scores = alloc<f32>(n)
  print_f64(scores[0] as f64)
}
